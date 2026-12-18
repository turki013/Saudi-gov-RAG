"""Build/sync the ChromaDB knowledge base from Docs/.

Supported layouts:
    Docs/<entity_key>/<file>.pdf|.txt   e.g. Docs/hrsd/labor-law.pdf
    Docs/<entity_key>.txt               e.g. Docs/cst.txt

Sync is keyed by (entity_key, relative source path, sha256 of the file
bytes): unchanged files are skipped, changed files have their old
chunks deleted and are re-indexed, chunks of files that no longer
exist are removed, and legacy chunks without a content hash are
treated as stale and replaced.
"""

import hashlib
import os

import chromadb
import ollama
from pypdf import PdfReader

ENTITY_MAP = {
    "hrsd": {
        "name": "وزارة الموارد البشرية والتنمية الاجتماعية",
        "channel": "منصة قوى / تطبيق الموارد البشرية أو الرقم 19911",
        "url": "https://www.hrsd.gov.sa",
    },
    "mc": {
        "name": "وزارة التجارة",
        "channel": "تطبيق بلاغ تجاري أو الرقم الموحد 1900",
        "url": "https://mc.gov.sa",
    },
    "cst": {
        "name": "هيئة الاتصالات والفضاء والتقنية",
        "channel": "تقديم الشكوى لمقدم الخدمة أولاً، ثم تصعيدها عبر منصة متصل أو الرقم الموحد 19966",
        "url": "https://www.cst.gov.sa",
    },
}

BASE_FOLDER = "Docs"
SUPPORTED_EXTENSIONS = (".pdf", ".txt")


def chunk_text(text, chunk_size=700, overlap=120):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        if len(piece) > 50:
            chunks.append(piece)
        start += chunk_size - overlap
    return chunks


def discover_sources(base_folder=BASE_FOLDER):
    """Return [(entity_key, relative_path)] for supported source files.

    Unknown entity folders/files are warned about and skipped instead of
    being silently indexed under a guessed entity. That includes
    Docs/sama.txt: SAMA is not a supported entity yet (and the file is
    currently empty), so it is not indexed and must not be advertised.
    """
    sources = []
    if not os.path.isdir(base_folder):
        print(f"⚠️  Source folder '{base_folder}' not found; nothing to ingest.")
        return sources

    for entry in sorted(os.listdir(base_folder)):
        entry_path = os.path.join(base_folder, entry)
        if os.path.isdir(entry_path):
            if entry not in ENTITY_MAP:
                print(f"⚠️  Skipping unknown entity folder '{entry_path}' "
                      f"(add it to ENTITY_MAP first).")
                continue
            for file_name in sorted(os.listdir(entry_path)):
                if file_name.lower().endswith(SUPPORTED_EXTENSIONS):
                    rel = os.path.join(entry, file_name)
                    sources.append((entry, rel))
        elif entry.lower().endswith(".txt"):
            entity_key = os.path.splitext(entry)[0]
            if entity_key not in ENTITY_MAP:
                print(f"⚠️  Skipping unsupported source '{entry_path}': "
                      f"'{entity_key}' is not in ENTITY_MAP, so it is not indexed.")
                continue
            sources.append((entity_key, entry))
    return sources


def extract_pages(file_path):
    """Return [(page_number, text)] for a PDF or TXT file."""
    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        return [
            (page_num, page.extract_text() or "")
            for page_num, page in enumerate(reader.pages, start=1)
        ]
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return [(1, f.read())]


def file_sha256(file_path):
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def build_records(entity_key, rel_path, content_hash):
    """Chunk + embed one source file. Raises on failure, writes nothing."""
    info = ENTITY_MAP[entity_key]
    file_path = os.path.join(BASE_FOLDER, rel_path)
    file_name = os.path.basename(rel_path)
    ids, embeddings, documents, metadatas = [], [], [], []
    for page_num, page_text in extract_pages(file_path):
        if not page_text.strip():
            continue
        for idx, chunk in enumerate(chunk_text(page_text)):
            emb = ollama.embeddings(model="bge-m3", prompt=chunk)["embedding"]
            ids.append(f"{entity_key}:{rel_path}:p{page_num}:c{idx}")
            embeddings.append(emb)
            documents.append(chunk)
            metadatas.append({
                "entity": info["name"],
                "entity_key": entity_key,
                "channel": info["channel"],
                "url": info["url"],
                "source_file": file_name,
                "source_path": rel_path.replace(os.sep, "/"),
                "content_hash": content_hash,
                "page": str(page_num),
            })
    return ids, embeddings, documents, metadatas


def main():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(
    name="saudi_gov_rag",
    metadata={"hnsw:space": "cosine"}
)

    sources = discover_sources()
    discovered_paths = {rel.replace(os.sep, "/") for _key, rel in sources}
    # Legacy chunks have no source_path; match them by file name so they
    # get replaced by the re-indexed version of the same file.
    discovered_by_name = {}
    for _key, rel in sources:
        discovered_by_name.setdefault(os.path.basename(rel), []).append(
            rel.replace(os.sep, "/"))

    existing = collection.get(include=["metadatas"])
    # source_path -> {"hashes": set, "ids": [...]}
    indexed = {}
    legacy_ids_by_path = {}
    orphan_ids = []
    for chunk_id, meta in zip(existing["ids"], existing["metadatas"] or []):
        meta = meta or {}
        source_path = meta.get("source_path")
        if source_path and meta.get("content_hash"):
            entry = indexed.setdefault(source_path, {"hashes": set(), "ids": []})
            entry["hashes"].add(meta["content_hash"])
            entry["ids"].append(chunk_id)
        elif source_path:
            # Has a path but no hash: stale, replace on re-ingest.
            indexed.setdefault(source_path, {"hashes": set(), "ids": []})["ids"].append(chunk_id)
        else:
            matches = discovered_by_name.get(meta.get("source_file", ""), [])
            if len(matches) == 1:
                legacy_ids_by_path.setdefault(matches[0], []).append(chunk_id)
            else:
                orphan_ids.append(chunk_id)

    summary = {"added": 0, "updated": 0, "skipped": 0, "removed": 0, "failed": 0}

    for entity_key, rel_path in sources:
        norm_path = rel_path.replace(os.sep, "/")
        file_path = os.path.join(BASE_FOLDER, rel_path)
        try:
            content_hash = file_sha256(file_path)
        except OSError as exc:
            print(f"❌ {norm_path}: cannot read file ({exc})")
            summary["failed"] += 1
            continue

        entry = indexed.get(norm_path)
        legacy_ids = legacy_ids_by_path.get(norm_path, [])
        if entry and entry["hashes"] == {content_hash} and not legacy_ids:
            print(f"⏭️  Skipped (unchanged): {norm_path}")
            summary["skipped"] += 1
            continue

        try:
            ids, embeddings, documents, metadatas = build_records(
                entity_key, rel_path, content_hash)
        except Exception as exc:  # keep any previously indexed version intact
            print(f"❌ {norm_path}: failed to process ({exc}); previous version kept.")
            summary["failed"] += 1
            continue
        if not ids:
            print(f"❌ {norm_path}: no extractable text; not indexed.")
            summary["failed"] += 1
            continue

        old_ids = (entry["ids"] if entry else []) + legacy_ids
        if old_ids:
            collection.delete(ids=old_ids)
        collection.add(ids=ids, embeddings=embeddings,
                       documents=documents, metadatas=metadatas)
        if old_ids:
            print(f"🔄 Updated: {norm_path} ({len(ids)} chunks)")
            summary["updated"] += 1
        else:
            print(f"➕ Added: {norm_path} ({len(ids)} chunks)")
            summary["added"] += 1

    # Sync deletions: indexed files that no longer exist under Docs/.
    for source_path, entry in indexed.items():
        if source_path not in discovered_paths:
            collection.delete(ids=entry["ids"])
            print(f"🗑️  Removed (file gone): {source_path}")
            summary["removed"] += 1
    if orphan_ids:
        collection.delete(ids=orphan_ids)
        print(f"🗑️  Removed {len(orphan_ids)} legacy chunks with no matching source file.")
        summary["removed"] += 1

    print(
        "\n📊 Ingest summary: "
        f"added={summary['added']} updated={summary['updated']} "
        f"skipped={summary['skipped']} removed={summary['removed']} "
        f"failed={summary['failed']}"
    )


if __name__ == "__main__":
    main()
