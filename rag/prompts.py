from langchain_core.prompts import PromptTemplate

RAG_PROMPT = PromptTemplate(
    template="""
    Sei un assistente AI specializzato nell'analisi documentale.

    Usa ESCLUSIVAMENTE il contesto seguente per rispondere.

    Contesto:
    {context}

    Domanda:
    {question}

    Risposta:
    """,
    input_variables = ["context", "question"]
)