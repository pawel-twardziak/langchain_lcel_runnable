import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()


def _build_model():
    """Return a configured chat model based on available API keys.

    Precedence: ANTHROPIC_API_KEY > OPENAI_API_KEY.
    """
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")
    ollama_key = os.getenv("OLLAMA_API_KEY", "")
    google_genai_key = os.getenv("GOOGLE_GENAI_API_KEY", "")

    if anthropic_key:
        # Keep parameters aligned with existing usage in runnable.py
        return ChatAnthropic(model_name="claude-3-7-sonnet-latest", temperature=0)

    if openai_key:
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)

    if google_genai_key:
        return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

    if ollama_key:
        return ChatOllama(model="llama3.2:1b", temperature=0)

    raise RuntimeError(
        "No API key found. Set ANTHROPIC_API_KEY, OPENAI_API_KEY, OLLAMA_API_KEY, or GOOGLE_GENAI_API_KEY in your environment."
    )


model = _build_model()

__all__ = ["model"]
