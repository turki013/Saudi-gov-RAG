import streamlit as st
import chromadb
import ollama
from rank_bm25 import BM25Okapi

from retrieval import route_query, tokenize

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
                routing = route_query(
                    user_complaint,
                    collection=collection,
                    chunk_ids=chunk_ids,
                    documents=documents,
                    metadatas=metadatas,
                    bm25=bm25,
                    top_k=4,
                )
                results = routing["results"]
                st.caption(f"🔍 درجة البعد الدلالي (Distance): {routing['best_distance']:.3f}")

                if routing["entity"] is None or not results:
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

الجهة المختصة حُددت عبر مسار التوجيه المشترك وهي: {routing['entity']}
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
