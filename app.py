import streamlit as st
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import pandas as pd
import json

# Page config
st.set_page_config(page_title="NER App", layout="centered")

# Title
st.title("🔍 Named Entity Recognition (NER)")
st.markdown("Enter a sentence below to detect named entities using BERT.")

# Load model only once
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("dbmdz/bert-large-cased-finetuned-conll03-english")
    model = AutoModelForTokenClassification.from_pretrained("dbmdz/bert-large-cased-finetuned-conll03-english")
    ner = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
    return ner

ner_pipeline = load_model()

# Input text
text = st.text_area("✏️ Input Text", height=150, placeholder="Type something like: Elon Musk founded SpaceX in the USA...")

# NER processing
if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        results = ner_pipeline(text)

        if results:
            # Convert to DataFrame
            df = pd.DataFrame([{
                "Entity": r["word"],
                "Label": r["entity_group"],
                "Confidence": round(r["score"], 2)
            } for r in results])

            # Filter by label type
            selected_labels = st.multiselect("Filter by Label Type", options=df["Label"].unique(), default=df["Label"].unique())
            filtered_df = df[df["Label"].isin(selected_labels)]

            # Display table
            st.markdown("### 📋 Extracted Entities")
            st.dataframe(filtered_df, use_container_width=True)

            # Highlighted text
            st.markdown("### 🌈 Highlighted Text")
            highlighted_text = text
            colors = {"PER": "#ffdce0", "ORG": "#d1eaff", "LOC": "#dcffe4", "MISC": "#f3f0ff"}

            for entity in results[::-1]:  # reverse to prevent index shifting
                word = entity["word"]
                label = entity["entity_group"]
                color = colors.get(label, "#e0e0e0")
                if word in highlighted_text:
                    highlighted_text = highlighted_text.replace(
                        word,
                        f"<mark style='background-color: {color}; padding: 2px 4px; border-radius: 4px;'>{word} ({label})</mark>"
                    )

            st.markdown(highlighted_text, unsafe_allow_html=True)

            # Download buttons
            st.markdown("### 📥 Export Results")
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            json_data = filtered_df.to_dict(orient="records")
            st.download_button("📄 Download CSV", data=csv, file_name="ner_results.csv", mime="text/csv")
            st.download_button("🗂️ Download JSON", data=json.dumps(json_data, indent=2), file_name="ner_results.json", mime="application/json")
        else:
            st.info("No named entities were found in the text.")
