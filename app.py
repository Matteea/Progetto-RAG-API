import os
import streamlit as st

from rag.loader import load_and_split_pdf
from rag.embeddings import get_embeddings
from rag.vectorstore import create_vector_store
from rag.llm import get_llm
from rag.chain import build_chain

from rag.config import UPLOAD_DIR

os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="Advanced RAG", layout="wide")

st.title("Advanced RAG PDF Chat")

# Sidebar
st.sidebar.header("Configurazione")

model_choice = st.sidebar.selectbox(
    "Modello",
    [
        "phi3",
        "gpt-4o-mini",
        "claude"
    ]
)

uploaded_file = st.file_uploader(
    "Carica un PDF",
    type="pdf"
)

if uploaded_file:

    pdf_path = os.path.join(
        UPLOAD_DIR,
        uploaded_file.name
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    st.info("Elaborazione documento...")

    chunks = load_and_split_pdf(pdf_path)

    embeddings = get_embeddings()

    vector_store = create_vector_store(
        chunks,
        embeddings
    )

    llm = get_llm(model_choice)

    qa_chain = build_chain(
        llm,
        vector_store
    )

    st.success("Documento pronto!")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    question = st.chat_input("Fai una domanda")

    if question:

        result = qa_chain.invoke({
            "question": question
        })

        answer = result["answer"]

        st.chat_message("user").write(question)

        st.chat_message("assistant").write(answer)

        with st.expander("Fonti usate"):

            for doc in result["source_documents"]:

                st.write(doc.page_content)
                st.divider()