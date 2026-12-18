import streamlit as st
import chromadb
import ollama
from rank_bm25 import BM25Okapi

st.set_page_config(page_title="موجّه الشكاوى الذكي", page_icon="⚖️", layout="centered")
st.title("⚖️ موجّه الشكاوى الحكومية الذكي (RAG)")
st.caption("مدعوم بـ Llama 3.2 + BGE-M3 + Hybrid Search (ChromaDB & BM25)")

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_or_create_collection(name="saudi_gov_rag")

collection = get_collection()

@st.cache_data
def load_corpus():
    all_data = collection.get()
    docs = all_data["documents"]
    metas = all_data["metadatas"]
    tokenized = [doc.split() for doc in docs]
    bm25 = BM25Okapi(tokenized) if docs else None
    return docs, metas, bm25

documents, metadatas, bm25 = load_corpus()

def hybrid_search(query, top_k=4):
    if not documents:
        return [], 999.0
    
    # 1. البحث الدلالي (BGE-M3 ممتاز لربط العامية بالفصحى)
    q_emb = ollama.embeddings(model="bge-m3", prompt=query)["embedding"]
    vec_res = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    distances = vec_res["distances"][0]
    best_distance = distances[0] if distances else 999.0
    
    # 2. البحث بالكلمات المفتاحية (BM25)
    bm25_scores = bm25.get_scores(query.split())
    top_bm25_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:2]

    # دمج النتائج مع إعطاء الأولوية للبحث الدلالي
    combined = {}
    for doc, meta in zip(vec_res["documents"][0], vec_res["metadatas"][0]):
        combined[doc] = meta
    for idx in top_bm25_idx:
        if documents[idx] not in combined:
            combined[documents[idx]] = metadatas[idx]

    return list(combined.items())[:top_k], best_distance

user_complaint = st.text_area(
    "اكتب مشكلتك أو شكواك بالعامية:",
    placeholder="مثال: شركتي تأخرت في تسليم راتبي شهرين ويبون يفصلوني بدون سبب..."
)

if st.button("وجهني للجهة المختصة", type="primary"):
    if user_complaint.strip():
        with st.spinner("جاري البحث في المواد النظامية..."):
            results, best_dist = hybrid_search(user_complaint, top_k=4)
            st.caption(f"🔍 درجة البعد الدلالي (Distance): {best_dist:.2f}")
            
            if not results or best_dist > 660:
                st.warning("عذراً، هذه الشكوى خارج نطاق الجهات والأنظمة المسجلة حالياً في قاعدة البيانات (الموارد البشرية، التجارة، الاتصالات، ساما).")
            else:
                context = ""
                for i, (doc, meta) in enumerate(results, 1):
                    src_file = meta.get("source_file", "الموقع الرسمي")
                    page = meta.get("page", "1")
                    context += f"\n[مرجع {i}] الجهة: {meta['entity']} | القناة: {meta['channel']} | المصدر: {src_file} (صفحة {page})\nالنص: {doc}\n"

                prompt = f"""أنت مستشار قانوني سعودي ذكي لتوجيه الشكاوى. اقرأ المراجع الرسمية التالية بعناية واستخدمها للرد على شكوى المستخدم.

المراجع الرسمية المسترجعة:
{context}

شكوى المستخدم:
{user_complaint}

التعليمات:
- حدد الجهة المختصة وقناة رفع الشكوى من المراجع أعلاه.
- استخرج أي مواد أو أحكام ذات صلة من النصوص المسترجعة (مثل فترة التجربة، ساعات العمل، الأجور، أو حماية المستهلك) واذكر اسم الملف ورقم الصفحة.
- إذا كانت المراجع تتعلق بجهة مختلفة تماماً عن موضوع الشكوى (مثل البناء والبلديات أو المرور)، قل بوضوح: "عذراً، هذه الشكوى خارج نطاق الجهات المسجلة حالياً في قاعدة البيانات."

اكتب الرد باللغة العربية وبالتنسيق التالي:
1. **الجهة المختصة:** 
2. **السند النظامي:** 
3. **طريقة رفع الشكوى:** 
4. **صياغة جاهزة للشكوى:** 
"""
                response = ollama.chat(
                    model="qwen2.5:3b", 
                    messages=[{"role": "user", "content": prompt}],
                    options={
                        "temperature": 0.1,      # يمنع التأليف والهلوسة
                        "repeat_penalty": 1.2,   # يمنع تكرار الجمل نهائياً
                        "num_predict": 400       # يحدد طول الرد عشان ما يطول ويخبط
                    }
                )
                
                st.markdown(response["message"]["content"])
                
                st.divider()
                st.subheader("📚 المصادر والصفحات المسترجعة:")
                for doc, meta in results:
                    src_file = meta.get("source_file", "الموقع الرسمي")
                    page = meta.get("page", "1")
                    with st.expander(f"📌 {meta['entity']} — {src_file} (صفحة {page})"):
                        st.write(doc)
                        source_url = meta.get("url", "")
                        if source_url:
                            st.markdown(f"🔗 **الرابط الرسمي:** [{source_url}]({source_url})")