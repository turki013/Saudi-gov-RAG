<div align="center">

<img src="assets/banner.svg" alt="موجّه الشكاوى الحكومية الذكي" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.63.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5.9-4A90E2?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-BGE--M3%20%7C%20Qwen-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Local](https://img.shields.io/badge/Privacy-100%25%20Local-0B6B45?style=for-the-badge&logo=shield&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-2EA44F?style=for-the-badge)

**[نظرة عامة](#-نظرة-عامة) · [الميزات](#-الميزات) · [كيف يعمل](#-كيف-يعمل) · [البدء السريع](#-البدء-السريع) · [إضافة جهة](#-إضافة-جهة-جديدة) · [التقييم](#-التقييم) · [الأسئلة الشائعة](#-استكشاف-الأخطاء)**

</div>

---

<div dir="rtl">

## 🧭 نظرة عامة

**موجّه الشكاوى الحكومية الذكي** مشروع RAG عربي يوجّه الشكاوى والطلبات الرسمية إلى الجهة السعودية المختصة، اعتمادًا على الأنظمة واللوائح المحلية. كل إجابة تُعرض مع **الجهة المختصة**، و**القناة الرسمية** لتقديم الشكوى، و**اسم الملف المصدر ورقم الصفحة**، حتى يقدر المستخدم يتحقق بنفسه.

> يكتب المستخدم سؤاله بالعربية العامية، والنظام يتولى الباقي: بحث، وتوجيه، وإظهار المصدر.

<br/>

<div align="center">

<!-- أضف لقطة شاشة للتطبيق هنا:
<img src="assets/screenshot.png" alt="واجهة التطبيق" width="85%"/>
-->

</div>

### مثال على المخرجات

| الحقل | القيمة |
|---|---|
| **السؤال** | شركة ما عطتني راتبي من شهرين، وين أشتكي؟ |
| **الجهة المختصة** | وزارة الموارد البشرية والتنمية الاجتماعية |
| **القناة الرسمية** | منصة قوى / الرقم الموحد 19911 |
| **المصدر** | اسم ملف الـPDF + رقم الصفحة |

---

## ✨ الميزات

<table dir="rtl">
<tr>
<td width="50%" valign="top">

### 🔎 بحث هجين
يجمع بين البحث الدلالي عبر **BGE-M3 + ChromaDB** والبحث بالكلمات المفتاحية عبر **BM25**، فيلتقط المعنى والمصطلح الدقيق معًا.

</td>
<td width="50%" valign="top">

### 🧠 توليد محلي
ردود موجّهة عبر **Qwen 2.5** تعمل محليًا من خلال **Ollama**.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🚧 رفض خارج النطاق
حد دلالي (`DISTANCE_THRESHOLD`) يفصل الاستفسارات التي لا تغطيها البيانات المسجلة بدل اختلاق إجابة.

</td>
<td width="50%" valign="top">

### 📎 شفافية المصدر
عرض الجهة، والقناة الرسمية، واسم الملف، ورقم الصفحة مع كل رد.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🔒 خصوصية كاملة
المعالجة والمحاكاة كلها محليًا، من دون إرسال أي بيانات إلى خادم سحابي.

</td>
<td width="50%" valign="top">

### ⚡ استيعاب ذكي
معالجة PDF وتقسيم النص مع تداخل بين الأجزاء، وتخزين دائم للمتجهات والـmetadata، وتخطي الملفات المخزنة مسبقًا.

</td>
</tr>
</table>

بالإضافة إلى واجهة عربية مبنية بـ**Streamlit**، ومجموعة تقييم بسيطة للحالات داخل النطاق وخارجه.

---

## ⚙️ كيف يعمل

</div>

```mermaid
flowchart LR
    A[📄 PDF أو نص رسمي] --> B[استخراج النص وتقسيمه]
    B --> C[BGE-M3 Embeddings]
    C --> D[(ChromaDB)]
    E[💬 سؤال المستخدم] --> F[بحث دلالي]
    E --> G[بحث BM25]
    D --> F
    F --> H[دمج النتائج]
    G --> H
    H --> T{ضمن حد المسافة؟}
    T -- نعم --> I[Qwen 2.5 عبر Ollama]
    T -- لا --> X[🚫 خارج النطاق]
    I --> J[✅ رد عربي مع المراجع]

    style A fill:#0B3D2A,stroke:#C9A24B,color:#fff
    style D fill:#0B3D2A,stroke:#C9A24B,color:#fff
    style I fill:#14704A,stroke:#C9A24B,color:#fff
    style J fill:#C9A24B,stroke:#0B3D2A,color:#062C1E
    style X fill:#7A1F1F,stroke:#fff,color:#fff
```

<div dir="rtl">

---

## 🏛️ الجهات والبيانات الحالية

| الجهة | مجلد البيانات | قناة الشكوى |
|---|---|---|
| وزارة الموارد البشرية والتنمية الاجتماعية | `Docs/hrsd` | منصة قوى / الرقم الموحد `19911` |
| وزارة التجارة | `Docs/mc` | تطبيق بلاغ تجاري / الرقم الموحد `1900` |

> [!IMPORTANT]
> المجلد `Docs` مخصص للمصادر المحلية. استخدم وثائق رسمية ومصرّحًا بإعادة استخدامها فقط.

---

## 🗂️ البنية

</div>

```text
RAG/
├── app.py            # واجهة Streamlit والبحث الهجين
├── ingest.py         # استخراج PDF وتجزئة النص والتخزين في ChromaDB
├── evaluate.py       # تقييم دقة التصنيف والرفض خارج النطاق
├── sources.json      # تعريف الجهات والقنوات ومواقعها الرسمية
├── Docs/             # مصادر PDF والنصوص المحلية
├── chroma_db/        # قاعدة المتجهات المحلية
├── assets/           # الشعار والبانر
├── requirements.txt
└── README.md
```

<div dir="rtl">

---

## 🚀 البدء السريع

### المتطلبات

- Python **3.10** أو أحدث
- [Ollama](https://ollama.com) مثبت ويعمل على الجهاز
- ملفات PDF قابلة لاستخراج النص منها
- اتصال إنترنت عند أول مرة فقط لتنزيل النماذج

### 1) استنساخ المشروع وتجهيز البيئة

</div>

```bash
git clone https://github.com/turki013/Saudi-gov-RAG
cd Saudi-gov-RAG

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

<div dir="rtl">

### 2) تنزيل نماذج Ollama

</div>

```bash
ollama pull bge-m3
ollama pull qwen2.5:3b
```

<div dir="rtl">

### 3) بناء قاعدة المعرفة

تأكد أن Ollama يعمل، ثم:

</div>

```bash
python ingest.py
```

<div dir="rtl">

### 4) تشغيل الواجهة

</div>

```bash
streamlit run app.py
```

<div dir="rtl">

افتح العنوان الذي يظهر في الطرفية، وغالبًا:

</div>

```text
http://localhost:8501
```

<div dir="rtl">

---

## ➕ إضافة جهة جديدة

1. أنشئ مجلدًا داخل `Docs` باسم مفتاح الجهة، مثل `hrsd` أو `mc`.
2. ضع ملفات PDF القابلة للاستخراج داخل المجلد.
3. أضف اسم الجهة والقناة والرابط إلى `ENTITY_MAP` داخل `ingest.py`.
4. شغّل `python ingest.py`.

> [!NOTE]
> الملفات التي تم تخزينها سابقًا يتم تخطيها حسب قيمة `source_file` في الـmetadata.

---

## 🧪 التقييم

شغّل مجموعة حالات الاختبار الداخلية:

</div>

```bash
python evaluate.py
```

<div dir="rtl">

يقارن السكربت بين الجهة المتوقعة والنتائج المسترجعة، ويختبر رفض الاستفسارات خارج النطاق بناءً على:

</div>

```python
DISTANCE_THRESHOLD = 660.0
```

<div dir="rtl">

> [!TIP]
> أضف حالات اختبار جديدة عند إضافة جهة أو تعديل بيانات المشروع أو حدود الاسترجاع.

---

## ⚠️ اعتبارات مهمة

> [!WARNING]
> هذا المشروع **مساعد بحثي وليس مرجعًا قانونيًا نهائيًا**. تحقق دائمًا من أحدث الأنظمة والأحكام عبر القنوات الرسمية المختصة.

- جودة النتائج تعتمد على جودة ملفات PDF وتوفر نص قابل للاستخراج.
- الملفات الممسوحة ضوئيًا قد لا تعمل من دون OCR.
- لا يُنصح برفع بيانات شخصية أو أسرار إلى نسخة عامة من المشروع.

---

## 🛠️ استكشاف الأخطاء

<details>
<summary><b>Ollama أو النموذج غير متاح</b></summary>

<br/>

</div>

```bash
ollama list
ollama serve
ollama pull bge-m3
ollama pull qwen2.5:3b
```

</details>

<details>
<summary><b>لا تظهر بيانات في واجهة Streamlit</b></summary>

<br/>

```bash
python ingest.py
streamlit run app.py
```

<div dir="rtl">

تأكد من وجود مجلد `chroma_db`، وأن قاعدة البيانات لم تُستبدل بتشغيل المشروع من مجلد مختلف.

</div>

</details>

<details>
<summary><b>مشكلة ترميز الطرفية في Windows</b></summary>

<br/>

<div dir="rtl">

إذا ظهرت الرسائل بأحرف غير صحيحة، استخدم UTF-8 قبل التشغيل:

</div>

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
```

</details>

<div dir="rtl">

---

## 🤝 المساهمة

- افتح **Issue** لاقتراح أو تقرير مشكلة.
- استخدم فرعًا مستقلًا لكل تعديل.
- أضف حالات تقييم عند تغيير منطق البحث أو حدود الاسترجاع.
- لا تضف محتوى غير رسمي أو مواد محمية من دون تصريح واضح.

## 📄 الترخيص

المشروع مرخص بموجب رخصة MIT. راجع [LICENSE](LICENSE) للتفاصيل.

</div>

---

<div align="center">

<img src="assets/logo.svg" alt="الشعار" width="64"/>

**موجّه الشكاوى الحكومية الذكي** · صُنع بعناية للمستخدم العربي 🇸🇦

</div>
