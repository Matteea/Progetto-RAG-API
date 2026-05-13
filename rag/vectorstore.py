from langchain_chroma import Chroma

from rag.config import CHROMA_DB_DIR


def create_vector_store(chunks, embeddings):
    vector_store = Chroma.from_documents(
        documents=chunks,
        embeddings=embeddings,
        persist_directory=CHROMA_DB_DIR
    )

    return vector_store


def load_vector_store(embeddings):
    return Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings
    )