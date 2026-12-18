import chromadb
import ollama

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="saudi_gov_rag")

DISTANCE_THRESHOLD = 660.0

TEST_CASES = [
    # --- الموارد البشرية ---
    {"query": "مديري يبي يمدد فترة التجربة 90 يوم ثانية بدون موافقة كتابية", "expected": "وزارة الموارد البشرية والتنمية الاجتماعية"},
    {"query": "الشركة تأخرت في صرف راتبي وما نزلت الأجر في وقته", "expected": "وزارة الموارد البشرية والتنمية الاجتماعية"},
    {"query": "يجبروني أشتغل 10 ساعات يومياً بدون احتساب ساعات العمل الإضافي", "expected": "وزارة الموارد البشرية والتنمية الاجتماعية"},
    {"query": "فصلوني من العمل تعسفياً بدون إشعار مسبق أو تعويض", "expected": "وزارة الموارد البشرية والتنمية الاجتماعية"},

    # --- وزارة التجارة ---
    {"query": "طلبت لابتوب من متجر إلكتروني وتأخروا في التوصيل ورفضوا يرجعون فلوسي", "expected": "وزارة التجارة"},
    {"query": "اشتريت منتج وطلع مقلد ومغشوش غير مطابق للمواصفات", "expected": "وزارة التجارة"},
    {"query": "المحل يبيع بضاعة منتهية الصلاحية ويغش المستهلكين", "expected": "وزارة التجارة"},
    {"query": "رفض التاجر فسخ العقد واسترجاع المبلغ بعد تأخر تسليم البضاعة", "expected": "وزارة التجارة"},

    # --- خارج النطاق (يجب رفضها) ---
    {"query": "الجار اللي جنبي بنى ملحق مخالف وسكر علي الشارع وين أرفع بلاغ؟", "expected": "OUT_OF_SCOPE"},
    {"query": "واحد صدم سيارتي وهرب وأبي أرفع بلاغ مرور", "expected": "OUT_OF_SCOPE"},
]

passed = 0
total = len(TEST_CASES)

print("🚀 Running RAG Evaluation...\n")

for i, case in enumerate(TEST_CASES, start=1):
    q = case["query"]
    expected = case["expected"]

    q_emb = ollama.embeddings(model="bge-m3", prompt=q)["embedding"]
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=4,
        include=["metadatas", "distances"]
    )

    best_dist = res["distances"][0][0]
    top_entities = [m.get("entity", "") for m in res["metadatas"][0]]

    if expected == "OUT_OF_SCOPE":
        is_ok = best_dist > DISTANCE_THRESHOLD
        status = "✅ PASS (Rejected)" if is_ok else f"❌ FAIL (Accepted, dist={best_dist:.1f})"
    else:
        is_ok = (best_dist <= DISTANCE_THRESHOLD) and (expected in top_entities)
        status = f"✅ PASS (dist={best_dist:.1f})" if is_ok else f"❌ FAIL (dist={best_dist:.1f}, got={top_entities[0]})"

    if is_ok:
        passed += 1

    print(f"[{i}/{total}] {status} | Query: {q[:45]}...")

accuracy = (passed / total) * 100
print(f"\n📊 Final Score: {passed}/{total} ({accuracy:.1f}%)")