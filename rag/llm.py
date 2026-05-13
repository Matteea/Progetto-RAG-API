import os

from langchain_community.llms import Ollama
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic


def get_llm(model_name):

    if model_name == "phi3":
        return Ollama(model="phi3")

    elif model_name == "gpt-4o-mini":
        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0
        )

    elif model_name == "claude":
        return ChatAnthropic(
            model="claude-3-haiku-20240307",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            temperature=0
        )

    else:
        raise ValueError("Modello non supportato")