"""Shared routing and retrieval logic for app.py and evaluate.py.

Both entry points route a query through :func:`route_query`, so the
path measured by the evaluation is the path served by the UI. The
classifier and embedding calls are injectable and Ollama is imported
lazily, which keeps this module unit-testable without a running
Ollama instance (see tests/test_retrieval.py).
"""

import re
import unicodedata
from collections import defaultdict

SCOPE_PROMPT = """صنّف الشكوى التالية برقم واحد فقط (1 أو 2 أو 3 أو 0):
1 = وزارة الموارد البشرية (راتب، عقد عمل، فصل تعسفي، إجازة، تأمينات، ساعات عمل، فترة تجربة، نقل رقم؟ لا!).
2 = وزارة التجارة (متجر، توصيل، منتج مقلد، غش، ضمان سيارة/وكالة، عيب مصنعي في جوال أو سلعة، فسخ عقد شراء، تخفيضات، مطعم).
3 = هيئة الاتصالات (إنترنت، باقة نت، شريحة جوال، فاتورة شركة اتصالات، رسائل تسويقية مزعجة، نقل رقم لمشغل آخر، تفعيل خدمة بدون طلب).
0 = خارج النطاق (جوازات، مرور، حادث سيارة، سرقة سيارة، مستشفى، مدرسة، بنك، جيران/بناء ملحق/بلدية).

أمثلة سريعة:
- وكالة ترفض تصلح سيارتي تحت الضمان -> 2
- اشتريت جوال وطلع فيه عيب مصنعي -> 2
- أبي أنقل رقمي لمشغل ثاني -> 3
- الجار بنى ملحق مخالف -> 0

السؤال: {query}
الرقم:"""

SCOPE_ENTITY_MAP = {
    "1": "وزارة الموارد البشرية والتنمية الاجتماعية",
    "2": "وزارة التجارة",
    "3": "هيئة الاتصالات والفضاء والتقنية",
}


# Arabic-Indic and Eastern Arabic-Indic digits, normalized before parsing.
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
# A standalone scope code: a single digit 0-3 that is not part of a
# longer number, so "10" or "12" never parse as code 1 or 2.
_SCOPE_CODE = re.compile(r"(?<!\d)([0-3])(?!\d)")


def parse_scope_code(answer) -> str | None:
    """Return the entity for the first standalone scope code in a reply.

    Codes 1-3 map to entities via SCOPE_ENTITY_MAP; code 0 (out of
    scope), a missing code, or digits embedded in a longer number
    return None.
    """
    match = _SCOPE_CODE.search(str(answer or "").translate(_ARABIC_DIGITS))
    if not match:
        return None
    return SCOPE_ENTITY_MAP.get(match.group(1))


def classify_entity(query: str, model: str = "qwen2.5:3b", chat=None) -> str | None:
    """Classify a complaint to a supported entity, or None if out of scope."""
    if chat is None:
        import ollama

        chat = ollama.chat
    resp = chat(
        model=model,
        messages=[{"role": "user", "content": SCOPE_PROMPT.format(query=query)}],
        options={"temperature": 0.0, "num_predict": 3},
    )
    return parse_scope_code(resp["message"]["content"])


def is_in_scope(query: str, model: str = "qwen2.5:3b", chat=None) -> bool:
    return classify_entity(query, model, chat=chat) is not None


# Empirical cutoff on the ChromaDB cosine distance of the closest
# BGE-M3 chunk. It is a heuristic calibrated on the current corpus,
# not a general constant: re-calibrate it (evaluate.py prints
# per-case distances) whenever the corpus or embedding model changes.
# It is a secondary gate only; scope classification is the primary
# out-of-scope decision, and neither guarantees the generated answer
# is correct.
DISTANCE_THRESHOLD = 0.70

# Arabic diacritics (tashkeel) and superscript alef.
_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670]")
_TATWEEL = "\u0640"
_TOKEN = re.compile(r"\w+", re.UNICODE)

_ALEF_VARIANTS = str.maketrans({
    "إ": "ا",
    "أ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
})


def normalize_arabic(text):
    """Light Arabic normalization for BM25 tokenization.

    Removes diacritics and tatweel, and unifies alef variants and
    alef-maqsura with ya, so a dialectal query matches formal text
    (e.g. "الإجازة" and "الاجازه" tokenize the same way apart from ة/ه,
    which is intentionally left alone).
    """
    text = unicodedata.normalize("NFC", text or "")
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = text.translate(_ALEF_VARIANTS)
    return text.lower()


def tokenize(text):
    """Normalize, then split into word tokens for BM25."""
    return _TOKEN.findall(normalize_arabic(text))


def rrf_merge(rankings, k=60, top_k=None):
    """Merge ranked id lists with Reciprocal Rank Fusion.

    ``rankings`` is a list of lists of chunk ids, best first. Returns a
    list of ``(chunk_id, score)`` sorted by score descending; ties keep
    first-appearance order so the result is deterministic. Merging is by
    chunk id, never by document text, so identical texts from different
    sources stay distinct and a strong BM25 hit can outrank weaker
    vector hits instead of being appended after them.
    """
    scores = {}
    first_seen = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk_id not in first_seen:
                first_seen[chunk_id] = len(first_seen)
    merged = sorted(
        scores.items(),
        key=lambda item: (-item[1], first_seen[item[0]]),
    )
    if top_k is not None:
        merged = merged[:top_k]
    return merged


def aggregate_entity_scores(scored_ids, id_to_entity):
    """Sum RRF scores per entity.

    ``scored_ids`` is the output of :func:`rrf_merge`; ``id_to_entity``
    maps chunk id -> entity name. Returns ``[(entity, score), ...]``
    sorted by score descending, so routing is decided by the retrieval
    evidence as a whole rather than by whichever chunk the LLM happens
    to focus on.
    """
    totals = defaultdict(float)
    first_seen = {}
    for chunk_id, score in scored_ids:
        entity = id_to_entity.get(chunk_id)
        if not entity:
            continue
        totals[entity] += score
        if entity not in first_seen:
            first_seen[entity] = len(first_seen)
    return sorted(
        totals.items(),
        key=lambda item: (-item[1], first_seen[item[0]]),
    )


def pick_entity(scored_ids, id_to_entity):
    """Return the top entity by aggregated RRF score, or None."""
    ranked = aggregate_entity_scores(scored_ids, id_to_entity)
    return ranked[0][0] if ranked else None


def _default_embed(query):
    import ollama

    return ollama.embeddings(model="bge-m3", prompt=query)["embedding"]


def route_query(query, *, collection, chunk_ids, documents, metadatas, bm25,
                classify=None, embed=None, top_k=4, candidates=10,
                threshold=DISTANCE_THRESHOLD):
    """Route a query to an entity and retrieve its supporting chunks.

    This is the single routing path used by both the Streamlit UI
    (app.py) and the evaluation (evaluate.py):

    1. ``classify`` maps the query to a supported entity, or None for
       out of scope.
    2. Vector search (ChromaDB) and BM25 are both restricted to the
       classified entity and merged with RRF.
    3. A best cosine distance above ``threshold`` is out of scope.

    ``classify`` and ``embed`` are injectable for testing; they
    default to the local Qwen2.5 3B scope router and BGE-M3
    embeddings via Ollama. Returns a dict with ``entity`` (None when
    out of scope), ``channel``, ``url``, ``results`` (a list of
    ``(document, metadata)`` pairs, empty when out of scope) and
    ``best_distance`` (the closest vector distance, reported even
    for out-of-scope queries so callers can inspect it).
    """
    classify = classify or classify_entity
    embed = embed or _default_embed
    outcome = {
        "entity": None,
        "channel": "",
        "url": "",
        "results": [],
        "best_distance": float("inf"),
    }
    if not documents:
        return outcome

    routed_entity = classify(query)
    where = {"entity": routed_entity} if routed_entity is not None else None
    vec_res = collection.query(
        query_embeddings=[embed(query)],
        n_results=min(candidates, len(documents)),
        where=where,
        include=["distances"],
    )
    vector_ranking = vec_res["ids"][0] if vec_res["ids"] else []
    distances = vec_res["distances"][0] if vec_res["distances"] else []
    outcome["best_distance"] = distances[0] if distances else float("inf")

    if routed_entity is None or outcome["best_distance"] > threshold:
        return outcome

    id_to_index = {chunk_id: i for i, chunk_id in enumerate(chunk_ids)}
    id_to_entity = {
        chunk_id: (meta or {}).get("entity", "")
        for chunk_id, meta in zip(chunk_ids, metadatas)
    }

    bm25_ranking = []
    if bm25 is not None:
        bm25_scores = bm25.get_scores(tokenize(query))
        bm25_ranking = [
            chunk_ids[i]
            for i in sorted(range(len(bm25_scores)),
                            key=lambda i: bm25_scores[i], reverse=True)
            if bm25_scores[i] > 0
            and id_to_entity.get(chunk_ids[i]) == routed_entity
        ][:candidates]

    merged = rrf_merge([vector_ranking, bm25_ranking])
    entity = pick_entity(merged, id_to_entity)
    if entity is None:
        return outcome

    results = [
        (documents[id_to_index[chunk_id]],
         metadatas[id_to_index[chunk_id]] or {})
        for chunk_id, _score in merged[:top_k]
        if chunk_id in id_to_index
    ]
    if not results:
        return outcome

    outcome.update(
        entity=entity,
        channel=results[0][1].get("channel", ""),
        url=results[0][1].get("url", ""),
        results=results,
    )
    return outcome
