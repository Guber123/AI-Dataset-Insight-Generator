import streamlit as st
import ollama
from rag_pipeline import create_vector_store, retrieve_context

# -----------------------------
# Streamlit Page Setup
# -----------------------------
st.set_page_config(page_title="AI Dataset Insight Generator", layout="centered")

st.title("AI Dataset Insight Generator")
st.write("Enter a dataset description to generate useful insights using RAG + Ollama.")

# -----------------------------
# Load Vector Store Once
# -----------------------------
@st.cache_resource
def setup_vectorstore():
    return create_vector_store()

vectorstore = setup_vectorstore()

# -----------------------------
# User Input
# -----------------------------
dataset_description = st.text_area(
    "Dataset Description",
    height=200,
    placeholder="Example: This dataset contains customer age, gender, location, purchase amount, product category, visit frequency, and cart abandonment status."
)

# -----------------------------
# Generate Button
# -----------------------------
if st.button("Generate Insights"):
    if dataset_description.strip():
        with st.spinner("Retrieving knowledge and generating insights..."):

            # Retrieve relevant RAG context
            context = retrieve_context(vectorstore, dataset_description)

            # Prompt for Ollama
            prompt = f"""
You are an expert Data Science Insight Assistant.

A user has described a dataset.

Dataset Description:
{dataset_description}

Relevant Industry Knowledge:
{context}

Your task is to generate:

1. Key trends to analyze
2. Important observations to look for
3. Recommended analysis areas
4. Suggested visualizations

Give the answer in clear bullet points under headings.
"""

            # Call Ollama local model
            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            output = response["message"]["content"]

            st.subheader("Generated Insights")
            st.write(output)

            st.subheader("Retrieved Context (RAG Evidence)")
            st.code(context)

    else:
        st.warning("Please enter a dataset description first.")