"""Evaluate entity routing through the same hybrid path as app.py.

Measures Top-1 entity accuracy (the entity picked by aggregating RRF
scores over vector top-10 + BM25 top-10) plus out-of-scope rejection
via DISTANCE_THRESHOLD, and prints every case's best distance so the
threshold can be calibrated instead of guessed.

Requires a populated chroma_db (run ingest.py first) and Ollama with
bge-m3. No result is hard-coded here: run it to get real numbers.
"""

import sys
from collections import defaultdict
import chromadb
import ollama
from rank_bm25 import BM25Okapi

from retrieval import DISTANCE_THRESHOLD, classify_entity, pick_entity, rrf_merge, tokenize

HRSD = "وزارة الموارد البشرية والتنمية الاجتماعية"
MC = "وزارة التجارة"
CST = "هيئة الاتصالات والفضاء والتقنية"
OUT_OF_SCOPE = "OUT_OF_SCOPE"

TEST_CASES = [
    # --- الموارد البشرية ---
    {"query": "مديري يبي يمدد فترة التجربة 90 يوم ثانية بدون موافقة كتابية", "expected": HRSD},
    {"query": "الشركة تأخرت في صرف راتبي وما نزلت الأجر في وقته", "expected": HRSD},
    {"query": "يجبروني أشتغل 10 ساعات يومياً بدون احتساب ساعات العمل الإضافي", "expected": HRSD},
    {"query": "فصلوني من العمل تعسفياً بدون إشعار مسبق أو تعويض", "expected": HRSD},
    {"query": "طلبت إجازة سنوية ورفضوها بدون سبب وين أشتكي", "expected": HRSD},
    {"query": "ما سجلوني في التأمينات الاجتماعية رغم إني أشتغل من سنة", "expected": HRSD},
    {"query": "خصموا من راتبي مبلغ كبير بدون ما يعلموني وش السبب", "expected": HRSD},
    {"query": "أشتغل بدون عقد عمل مكتوب والشركة تماطل", "expected": HRSD},

    # --- وزارة التجارة ---
    {"query": "طلبت لابتوب من متجر إلكتروني وتأخروا في التوصيل ورفضوا يرجعون فلوسي", "expected": MC},
    {"query": "اشتريت منتج وطلع مقلد ومغشوش غير مطابق للمواصفات", "expected": MC},
    {"query": "المحل يبيع بضاعة منتهية الصلاحية ويغش المستهلكين", "expected": MC},
    {"query": "رفض التاجر فسخ العقد واسترجاع المبلغ بعد تأخر تسليم البضاعة", "expected": MC},
    {"query": "الوكالة ترفض تصلح سيارتي وهي لسى تحت الضمان", "expected": MC},
    {"query": "متجر رفع الأسعار وقت التخفيضات وكتب خصم وهمي", "expected": MC},
    {"query": "اشتريت جوال وطلع فيه عيب مصنعي والمحل يرفض الاستبدال", "expected": MC},
    {"query": "مطعم ما يلتزم بعرض السعرات ولا الأسعار على المنيو", "expected": MC},

    # --- هيئة الاتصالات والفضاء والتقنية ---
    {"query": "شركة الاتصالات خصمت من فاتورتي مبلغ ما أعرف وشو", "expected": CST},
    {"query": "النت عندي يقطع كل يوم ومقدم الخدمة ما يرد على شكواي", "expected": CST},
    {"query": "فعلوا لي خدمة مدفوعة بدون ما أطلبها وخصموا من رصيدي", "expected": CST},
    {"query": "أبي أنقل رقمي لمشغل ثاني وشركتي الحالية ترفض", "expected": CST},
    {"query": "توصلني رسائل تسويقية مزعجة كل يوم وما قدرت أوقفها", "expected": CST},
    {"query": "طلبت إلغاء شريحتي ولسى يخصمون علي اشتراك شهري", "expected": CST},
    {"query": "سرعة الإنترنت عندي أقل بكثير من الباقة اللي أدفع لها", "expected": CST},

    # --- خارج النطاق (يجب رفضها) ---
    {"query": "الجار اللي جنبي بنى ملحق مخالف وسكر علي الشارع وين أرفع بلاغ؟", "expected": OUT_OF_SCOPE},
    {"query": "واحد صدم سيارتي وهرب وأبي أرفع بلاغ مرور", "expected": OUT_OF_SCOPE},
    {"query": "أبي أجدد جواز سفري وش الأوراق المطلوبة", "expected": OUT_OF_SCOPE},
    {"query": "المستشفى أجل موعد عمليتي ثلاث مرات وين أشتكي", "expected": OUT_OF_SCOPE},
    {"query": "ولدي ما انقبل في المدرسة اللي جنب بيتنا وش أسوي", "expected": OUT_OF_SCOPE},
    {"query": "البنك رفض يعطيني بطاقة ائتمانية بدون ما يوضح السبب", "expected": OUT_OF_SCOPE},
    {"query": "انسرقت سيارتي من قدام البيت وين أبلغ", "expected": OUT_OF_SCOPE},
]


def hybrid_route(collection, chunk_ids, documents, metadatas, bm25, query, candidates=10):
    """Same routing path as app.py; returns (predicted_entity, best_distance)."""
    q_emb = ollama.embeddings(model="bge-m3", prompt=query)["embedding"]
    routed_entity = classify_entity(query)
    where = {"entity": routed_entity} if routed_entity is not None else None
    vec_res = collection.query(
        query_embeddings=[q_emb],
        n_results=min(candidates, len(documents)),
        where=where,
        include=["distances"],
    )
    vector_ranking = vec_res["ids"][0]
    distances = vec_res["distances"][0]
    best_distance = distances[0] if distances else float("inf")
    if routed_entity is None:
        return OUT_OF_SCOPE, best_distance
    bm25_scores = bm25.get_scores(tokenize(query))
    id_to_entity = {
        chunk_id: (meta or {}).get("entity", "")
        for chunk_id, meta in zip(chunk_ids, metadatas)
    }
    bm25_ranking = [
        chunk_ids[i]
        for i in sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
        if bm25_scores[i] > 0 and id_to_entity.get(chunk_ids[i]) == routed_entity
    ][:candidates]

    merged = rrf_merge([vector_ranking, bm25_ranking])
    entity = pick_entity(merged, id_to_entity)
    if entity is None or best_distance > DISTANCE_THRESHOLD:
        return OUT_OF_SCOPE, best_distance
    return entity, best_distance


def main():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(
    name="saudi_gov_rag",
    metadata={"hnsw:space": "cosine"}
)

    all_data = collection.get(include=["documents", "metadatas"])
    chunk_ids = all_data["ids"]
    documents = all_data["documents"]
    metadatas = all_data["metadatas"]
    if not documents:
        print("❌ قاعدة المعرفة فارغة: شغّل `python ingest.py` أولاً، ثم أعد التقييم.")
        sys.exit(1)

    bm25 = BM25Okapi([tokenize(doc) for doc in documents])

    print(f"🚀 Running RAG evaluation ({len(TEST_CASES)} cases, "
          f"DISTANCE_THRESHOLD={DISTANCE_THRESHOLD})...\n")

    per_group = defaultdict(lambda: [0, 0])  # expected -> [passed, total]
    in_scope_distances = []
    out_scope_distances = []

    for i, case in enumerate(TEST_CASES, start=1):
        predicted, best_dist = hybrid_route(
            collection, chunk_ids, documents, metadatas, bm25, case["query"])
        expected = case["expected"]
        is_ok = predicted == expected

        per_group[expected][1] += 1
        if is_ok:
            per_group[expected][0] += 1
        if expected == OUT_OF_SCOPE:
            out_scope_distances.append(best_dist)
        else:
            in_scope_distances.append(best_dist)

        status = "✅ PASS" if is_ok else f"❌ FAIL (got={predicted})"
        print(f"[{i}/{len(TEST_CASES)}] {status} | dist={best_dist:.3f} | {case['query'][:45]}...")

    total_passed = sum(passed for passed, _ in per_group.values())
    print("\n📊 Top-1 routing accuracy by group:")
    for group, (passed, total) in per_group.items():
        print(f"   {group}: {passed}/{total} ({passed / total * 100:.1f}%)")
    print(f"   Overall: {total_passed}/{len(TEST_CASES)} "
          f"({total_passed / len(TEST_CASES) * 100:.1f}%)")

    # مسافات الحالات لمعايرة الحد: المفروض مسافات داخل النطاق أصغر من
    # مسافات خارج النطاق، والحد بينهما.
    if in_scope_distances:
        print(f"\n🔎 In-scope distances:  min={min(in_scope_distances):.3f} "
              f"max={max(in_scope_distances):.3f}")
    if out_scope_distances:
        print(f"🔎 Out-of-scope distances: min={min(out_scope_distances):.3f} "
              f"max={max(out_scope_distances):.3f}")
    print("   راجع التداخل بين المجموعتين قبل تعديل DISTANCE_THRESHOLD في retrieval.py.")


if __name__ == "__main__":
    main()
