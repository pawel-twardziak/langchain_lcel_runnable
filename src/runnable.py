import argparse
from typing import Annotated

from dotenv import load_dotenv
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (ConfigurableField, RunnableAssign,
                                      RunnableBranch, RunnableLambda,
                                      RunnableParallel, RunnablePassthrough,
                                      RunnablePick, RunnableSequence,
                                      RunnableWithFallbacks,
                                      RunnableWithMessageHistory)
from langchain_core.runnables.base import RunnableEach
from langchain_core.runnables.configurable import RunnableConfigurableFields
from langchain_core.runnables.retry import RunnableRetry
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from config import model

load_dotenv()

parser = argparse.ArgumentParser(
    description="LangChain LCEL examples", formatter_class=argparse.RawTextHelpFormatter
)
parser.add_argument(
    "--mode",
    choices=[
        "basic",
        "sequence",
        "lambda",
        "passthrough",
        "parallel",
        "assign",
        "pick",
        "each",
        "branch",
        "retry",
        "fallbacks",
        "history",
        "configurable",
        "langgraph",
    ],
    default="basic",
    help=(
        "Run mode (ordered by learning progression):\n"
        "\n"
        "Foundation (Essential LCEL):\n"
        "  'basic' - basic chain: prompt → model → parser\n"
        "  'sequence' - RunnableSequence for step composition\n"
        "  'lambda' - RunnableLambda for wrapping functions as LCEL steps\n"
        "  'passthrough' - RunnablePassthrough for identity with optional additions\n"
        "\n"
        "Data Operations:\n"
        "  'parallel' - RunnableParallel for parallelism & custom functions\n"
        "  'assign' - RunnableAssign for adding fields to input dict\n"
        "  'pick' - RunnablePick for selecting keys from dict\n"
        "  'each' - RunnableEach for mapping over list inputs\n"
        "\n"
        "Control Flow:\n"
        "  'branch' - RunnableBranch for conditional flow\n"
        "  'retry' - RunnableRetry for automatic retry with .with_retry\n"
        "  'fallbacks' - RunnableWithFallbacks for fallback handling\n"
        "\n"
        "Advanced Features:\n"
        "  'history' - RunnableWithMessageHistory for managing chat history\n"
        "  'configurable' - RunnableConfigurableFields for runtime parameters\n"
        "  'langgraph' - LangGraph StateGraph minimal version"
    ),
)
args = parser.parse_args()

from runnable_api import run_mode

run_mode(args.mode, emit=print)
import sys

sys.exit(0)
