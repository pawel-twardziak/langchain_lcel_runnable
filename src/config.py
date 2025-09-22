import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

load_dotenv()


def _build_model():
    """Return a configured chat model based on available API keys.

    Precedence: ANTHROPIC_API_KEY > OPENAI_API_KEY.
    """
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")

    if anthropic_key:
        # Keep parameters aligned with existing usage in runnable.py
        return ChatAnthropic(
            model_name="claude-3-7-sonnet-latest", timeout=60000, stop=None
        )

    if openai_key:
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)

    raise RuntimeError(
        "No API key found. Set ANTHROPIC_API_KEY or OPENAI_API_KEY in your environment."
    )


model = _build_model()

__all__ = ["model"]
