from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory

from rag.config import DEFAULT_K



def build_chain(llm, vector_store):

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": DEFAULT_K}
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key = "answer"
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True
    )

    return chain