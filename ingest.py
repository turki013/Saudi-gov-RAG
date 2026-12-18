import os
import chromadb
import ollama
from pypdf import PdfReader

ENTITY_MAP = {
    "hrsd": {
        "name": "وزارة الموارد البشرية والتنمية الاجتماعية",
        "channel": "منصة قوى / تطبيق الموارد البشرية أو الرقم 19911",
        "url": "https://www.hrsd.gov.sa"
    },
    "mc": {
        "name": "وزارة التجارة",
        "channel": "تطبيق بلاغ تجاري أو الرقم الموحد 1900",
        "url": "https://mc.gov.sa"
    }
}

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="saudi_gov_rag")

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

existing_data = collection.get(include=["metadatas"])
processed_files = set()
for meta in existing_data["metadatas"] or []:
    if meta and "source_file" in meta:
        processed_files.add(meta["source_file"])

print(f"Stored files in the database: {len(processed_files)}")

base_folder = "Docs"

for entity_name in os.listdir(base_folder):
    entity_path = os.path.join(base_folder, entity_name)

    if os.path.isdir(entity_path):
        print("Entity folder found")

        for file_name in os.listdir(entity_path):
            if file_name.endswith(".pdf"):
                if file_name in processed_files:
                    print("   Skipped (already stored)")
                else:
                    print("   New file (processing)")
                    file_path = os.path.join(entity_path, file_name)
                    reader = PdfReader(file_path)
                    added_chunks = 0
                    info = ENTITY_MAP.get(
                        entity_name,
                        {
                            "name": entity_name,
                            "channel": "القناة الرسمية للجهة",
                            "url": ""
                        }
                    )

                    for page_num, page in enumerate(reader.pages, start=1):
                        page_text = page.extract_text() or ""
                        print(f"      Page {page_num}: characters = {len(page_text)}")
                        if not page_text.strip():
                            continue

                        chunks = chunk_text(page_text)
                        for idx, chunk in enumerate(chunks):
                            emb = ollama.embeddings(model="bge-m3", prompt=chunk)["embedding"]
                            collection.add(
                                ids=[f"{entity_name}_{file_name}_p{page_num}_c{idx}"],
                                embeddings=[emb],
                                documents=[chunk],
                                metadatas=[{
                                    "entity": info["name"],
                                    "channel": info["channel"],
                                    "url": info["url"],
                                    "source_file": file_name,
                                    "page": str(page_num)
                                }]
                            )
                            added_chunks += 1
                    if added_chunks:
                        print(f"   File stored ({added_chunks} chunks)")
                    else:
                        print("   No extractable text; file was not marked as stored")