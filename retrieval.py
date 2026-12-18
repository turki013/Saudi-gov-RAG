"""Pure retrieval helpers shared by app.py and evaluate.py.

No Streamlit/Ollama/ChromaDB imports here, so this module can be unit
tested on its own (see tests/test_retrieval.py).
"""

import re
import unicodedata
from collections import defaultdict

# Empirical cutoff on the ChromaDB (squared L2) distance of the closest
# BGE-M3 chunk. It was picked by eyeballing distances on the current
# corpus, not derived from a labelled calibration set, so treat it as a
# heuristic: re-calibrate it (evaluate.py prints per-case distances)
# whenever the corpus or the embedding model changes. It only gates
# out-of-scope questions; it does not guarantee the generated answer is
# correct.
DISTANCE_THRESHOLD = 660.0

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
