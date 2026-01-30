import streamlit as st
from crawler import extract_website_text
from chunker import chunk_text
from embeddings import create_or_load_vectorstore
from qa import build_qa_chain
from config import DATA_DIR
import os

st.set_page_config(page_title="Website Chatbot", layout="wide")
st.title("🌐 Website-Based AI Chatbot")

if "qa" not in st.session_state:
    st.session_state.qa = None

url = st.text_input("Enter Website URL")

if st.button("Index Website"):
    try:
        with st.spinner("Crawling website..."):
            text, title = extract_website_text(url)

        if not text.strip():
            st.error("No usable content found.")
        else:
            os.makedirs(DATA_DIR, exist_ok=True)
            docs = chunk_text(text, {"source": url, "title": title})

            with st.spinner("Creating embeddings..."):
                vectorstore = create_or_load_vectorstore(docs)
                st.session_state.qa = build_qa_chain(vectorstore)

            st.success("Website indexed successfully!")

    except Exception as e:
        st.error(f"Error: {e}")

question = st.text_input("Ask a question about the website")

if question and st.session_state.qa:
    with st.spinner("Thinking..."):
        result = st.session_state.qa.run(question)
        st.write("### 🤖 Answer")
        st.write(result)
