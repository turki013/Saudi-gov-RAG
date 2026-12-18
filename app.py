import streamlit as st
import chromadb
import ollama
from rank_bm25 import BM25Okapi

from retrieval import DISTANCE_THRESHOLD, pick_entity, rrf_merge, tokenize

st.set_page_config(page_title="موجّه الشكاوى الذكي", page_icon="⚖️", layout="centered")
st.title("⚖️ موجّه الشكاوى الحكومية الذكي (RAG)")
st.caption("مدعوم بـ Qwen2.5 3B + BGE-M3 + Hybrid Search (ChromaDB & BM25) — كل شيء محلي")

# الجهات المدعومة فعلياً في قاعدة المعرفة الحالية (تطابق ENTITY_MAP في ingest.py)
SUPPORTED_ENTITIES = "وزارة الموارد البشرية والتنمية الاجتماعية، وزارة التجارة، هيئة الاتصالات والفضاء والتقنية"

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_or_create_collection(
    name="saudi_gov_rag",
    metadata={"hnsw:space": "cosine"}
)

collection = get_collection()

@st.cache_data
def load_corpus():
    all_data = collection.get(include=["documents", "metadatas"])
    ids = all_data["ids"]
    docs = all_data["documents"]
    metas = all_data["metadatas"]
    tokenized = [tokenize(doc) for doc in docs]
    bm25 = BM25Okapi(tokenized) if docs else None
    return ids, docs, metas, bm25

chunk_ids, documents, metadatas, bm25 = load_corpus()
id_to_index = {chunk_id: i for i, chunk_id in enumerate(chunk_ids)}
id_to_entity = {
    chunk_id: (meta or {}).get("entity", "")
    for chunk_id, meta in zip(chunk_ids, metadatas)
}

def hybrid_search(query, top_k=4, candidates=10):
    """Vector top-N + BM25 top-N merged with RRF.

    Returns (results, best_distance, routing) where results is a list of
    (document, metadata) pairs and routing is the entity/channel/url
    decided by aggregating RRF scores per entity — not by the LLM.
    """
    if not documents:
        return [], float("inf"), None

    # 1. البحث الدلالي (BGE-M3 يربط العامية بالفصحى بشكل جيد)
    q_emb = ollama.embeddings(model="bge-m3", prompt=query)["embedding"]
    vec_res = collection.query(
        query_embeddings=[q_emb],
        n_results=min(candidates, len(documents)),
        include=["distances"],
    )
    vector_ranking = vec_res["ids"][0]
    distances = vec_res["distances"][0]
    best_distance = distances[0] if distances else float("inf")

    # 2. البحث بالكلمات المفتاحية (BM25) مع تطبيع عربي خفيف
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_ranking = [
        chunk_ids[i]
        for i in sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
        if bm25_scores[i] > 0
    ][:candidates]

    # 3. الدمج بـ RRF على مستوى الـchunk id، فتصل نتائج BM25 القوية
    #    للسياق بدل أن تُقصّ بعد نتائج الـvector.
    merged = rrf_merge([vector_ranking, bm25_ranking])

    # الجهة تُحسم بتجميع نقاط RRF لكل جهة على كامل المرشحين المدمجين.
    entity = pick_entity(merged, id_to_entity)
    routing = None
    if entity:
        for chunk_id, _score in merged:
            meta = metadatas[id_to_index[chunk_id]] or {}
            if meta.get("entity") == entity:
                routing = {
                    "entity": entity,
                    "channel": meta.get("channel", ""),
                    "url": meta.get("url", ""),
                }
                break

    results = [
        (documents[id_to_index[chunk_id]], metadatas[id_to_index[chunk_id]] or {})
        for chunk_id, _score in merged[:top_k]
    ]
    return results, best_distance, routing

user_complaint = st.text_area(
    "اكتب مشكلتك أو شكواك بالعامية:",
    placeholder="مثال: شركتي تأخرت في تسليم راتبي شهرين ويبون يفصلوني بدون سبب..."
)

if st.button("وجهني للجهة المختصة", type="primary"):
    if user_complaint.strip():
        with st.spinner("جاري البحث في المواد النظامية..."):
            if not documents:
                st.error("قاعدة المعرفة فارغة. شغّل `python ingest.py` أولاً ثم أعد تشغيل الواجهة.")
            else:
                results, best_dist, routing = hybrid_search(user_complaint, top_k=4)
                st.caption(f"🔍 درجة البعد الدلالي (Distance): {best_dist:.2f}")

                if not results or routing is None or best_dist > DISTANCE_THRESHOLD:
                    st.warning(
                        "عذراً، هذه الشكوى خارج نطاق الجهات المسجلة حالياً في قاعدة البيانات "
                        f"({SUPPORTED_ENTITIES})."
                    )
                else:
                    context = ""
                    for i, (doc, meta) in enumerate(results, 1):
                        src_file = meta.get("source_file", "الموقع الرسمي")
                        page = meta.get("page", "1")
                        context += f"\n[مرجع {i}] الجهة: {meta.get('entity', '')} | المصدر: {src_file} (صفحة {page})\nالنص: {doc}\n"

                    prompt = f"""أنت مساعد عربي يشرح للمستخدم أين يرفع شكواه، اعتماداً على المراجع الرسمية المسترجعة فقط. لست مستشاراً قانونياً ولا تقدم استشارة قانونية ملزمة.

الجهة المختصة حُددت برمجياً من نتائج البحث وهي: {routing['entity']}
قناة رفع الشكوى: {routing['channel']}
هذه الجهة والقناة ثابتتان: لا تغيّرهما ولا تقترح جهة أخرى.

المراجع الرسمية المسترجعة:
{context}

شكوى المستخدم:
{user_complaint}

التعليمات:
- اشرح باختصار لماذا هذه الجهة هي المختصة، مستنداً فقط إلى المراجع أعلاه، واذكر اسم الملف ورقم الصفحة عند الاستشهاد.
- لا تضف مواد أو أحكاماً أو أرقاماً غير موجودة في المراجع. إذا لم تكفِ المراجع لشرح نقطة ما، قل ذلك صراحة بدل التخمين.
- صِغ مسودة شكوى قصيرة من كلام المستخدم نفسه دون إضافة وقائع جديدة.

اكتب الرد باللغة العربية وبالتنسيق التالي:
1. **الجهة المختصة:** {routing['entity']}
2. **السند النظامي من المراجع:**
3. **طريقة رفع الشكوى:** {routing['channel']}
4. **صياغة جاهزة للشكوى:**
"""
                    response = ollama.chat(
                        model="qwen2.5:3b",
                        messages=[{"role": "user", "content": prompt}],
                        options={
                            "temperature": 0.1,      # يقلل العشوائية، ولا يمنع الهلوسة بحد ذاته
                            "repeat_penalty": 1.2,   # يقلل تكرار الجمل
                            "num_predict": 400       # يحدد طول الرد
                        }
                    )

                    st.markdown(response["message"]["content"])

                    st.divider()
                    st.subheader("📚 المصادر والصفحات المسترجعة:")
                    for doc, meta in results:
                        src_file = meta.get("source_file", "الموقع الرسمي")
                        page = meta.get("page", "1")
                        with st.expander(f"📌 {meta.get('entity', '')} — {src_file} (صفحة {page})"):
                            st.write(doc)
                            source_url = meta.get("url", "")
                            if source_url:
                                st.markdown(f"🔗 **الرابط الرسمي:** [{source_url}]({source_url})")
