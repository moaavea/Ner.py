import streamlit as st
import spacy
from spacy import displacy
import pandas as pd

# 📌 Load SpaCy Model
@st.cache_resource
def load_model():
    return spacy.load("en_core_web_sm")

nlp = load_model()

# -----------------------
# UI
# -----------------------
st.markdown(
    """
    <div style='text-align: center;'>
        <h1 style='color:green;'>🔎 Named Entity Recognition (NER)</h1>
        <p>Extract, visualize and analyze entities from text.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# 📝 Text input (default empty)
text = st.text_area("✍️ Enter your text here:")

# ▶️ Buttons (side by side)
col1, col2 = st.columns(2)

with col1:
    if st.button("🚀 Extract Entities"):
        if text.strip():
            doc = nlp(text)

            if doc.ents:
                # ✅ Extracted Entities
                st.subheader("✅ Extracted Entities")
                for ent in doc.ents:
                    st.write(f"**{ent.text}** → {ent.label_}")

                # 📌 Highlighted Entities
                st.subheader("📌 Highlighted  visualization")
                html = displacy.render(doc, style="ent", jupyter=False)
                st.markdown(html, unsafe_allow_html=True)

                # 📊 Entities in Table
                st.subheader("📊 Entities in Table View")
                entities = [(ent.text, ent.label_) for ent in doc.ents]
                df_entities = pd.DataFrame(entities, columns=["Entity", "Label"])
                st.dataframe(df_entities)
