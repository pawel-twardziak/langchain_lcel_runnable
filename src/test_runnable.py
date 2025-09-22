#!/usr/bin/env python3
"""
Comprehensive test suite for runnable.py LCEL examples.
Tests all modes to ensure correct functionality and educational value.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from typing import Annotated

# Import the modules we need to test
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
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


class TestRunnableScript:
    """Test suite for the runnable.py script execution."""

    @pytest.fixture
    def runnable_script(self):
        """Path to the runnable.py script."""
        return Path(__file__).parent / "runnable.py"

    @pytest.fixture
    def mock_model(self):
        """Mock ChatAnthropic model for testing."""
        mock = MagicMock()
        mock.invoke.return_value = "Mocked response"
        mock.batch.return_value = ["Response A", "Response B", "Response C"]
        mock.stream.return_value = ["Mocked ", "streaming ", "response"]
        mock.configurable_fields.return_value = mock
        return mock

    def run_mode(self, runnable_script, mode, timeout=60):
        """Helper to run a specific mode and capture output.

        Ensure offline-safe execution by enabling the fake model.
        """
        try:
            env = dict(os.environ)
            env.setdefault("LCEL_TEST_MODE", "1")
            result = subprocess.run(
                [sys.executable, str(runnable_script), "--mode", mode],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=runnable_script.parent,
                env=env,
            )
            return result
        except subprocess.TimeoutExpired:
            pytest.fail(f"Mode '{mode}' timed out after {timeout} seconds")

    @pytest.mark.parametrize(
        "mode",
        [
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
    )
    def test_mode_execution(self, runnable_script, mode):
        """Test that each mode executes without errors."""
        result = self.run_mode(runnable_script, mode)

        # Check that the script ran successfully
        assert (
            result.returncode == 0
        ), f"Mode '{mode}' failed with stderr: {result.stderr}"

        # Check that output contains expected mode indicator
        # Special case for langgraph mode which has a different format
        if mode == "langgraph":
            assert (
                f"Running LangGraph mode" in result.stdout
            ), f"Mode '{mode}' output missing expected header"
        else:
            assert (
                f"Running {mode} mode" in result.stdout
            ), f"Mode '{mode}' output missing expected header"

        # Ensure output is not empty
        assert len(result.stdout.strip()) > 0, f"Mode '{mode}' produced no output"

    def test_invalid_mode(self, runnable_script):
        """Test that invalid mode produces appropriate error."""
        result = self.run_mode(runnable_script, "invalid_mode")

        # Should fail with non-zero exit code
        assert result.returncode != 0, "Invalid mode should fail"

        # Should contain error message about invalid choice
        assert (
            "invalid choice" in result.stderr.lower()
        ), "Should show invalid choice error"

    def test_help_output(self, runnable_script):
        """Test that help output contains all modes and descriptions."""
        result = subprocess.run(
            [sys.executable, str(runnable_script), "--help"],
            capture_output=True,
            text=True,
            cwd=runnable_script.parent,
        )

        assert result.returncode == 0, "Help should execute successfully"

        # Check that all modes are listed in help
        expected_modes = [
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
        ]

        for mode in expected_modes:
            assert f"'{mode}'" in result.stdout, f"Mode '{mode}' missing from help"

        # Check section headers are present
        assert "Foundation (Essential LCEL)" in result.stdout
        assert "Data Operations" in result.stdout
        assert "Control Flow" in result.stdout
        assert "Advanced Features" in result.stdout


class TestLCELComponents:
    """Test individual LCEL components used in the examples."""

    @pytest.fixture
    def mock_model(self):
        """Mock model for testing."""
        from langchain_core.messages import AIMessage

        mock = MagicMock()
        mock.invoke.return_value = AIMessage(content="test response")
        mock.batch.return_value = [
            AIMessage(content="response1"),
            AIMessage(content="response2"),
        ]
        return mock

    def test_basic_chain_construction(self, mock_model):
        """Test basic chain construction: prompt | model | parser."""
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a concise assistant."),
                ("human", "Summarize in 1 sentence: {text}"),
            ]
        )
        output_parser = StrOutputParser()

        # Test chain construction
        chain = prompt | mock_model | output_parser
        assert isinstance(chain, RunnableSequence)

        # Test that we have the right number of steps
        assert len(chain.steps) == 3

        # Test that first and last components are what we expect
        assert chain.steps[0] == prompt
        assert chain.steps[2] == output_parser

        # Verify the chain is callable
        assert hasattr(chain, "invoke")
        assert hasattr(chain, "batch")
        assert hasattr(chain, "stream")

    def test_runnable_lambda(self):
        """Test RunnableLambda functionality."""
        # Simple lambda
        inc = RunnableLambda(lambda x: x + 1)
        assert inc.invoke(5) == 6

        # Dictionary lambda
        upper_lambda = RunnableLambda(
            lambda data: {"text": data["text"].upper(), "original": data["text"]}
        )
        result = upper_lambda.invoke({"text": "hello"})
        assert result == {"text": "HELLO", "original": "hello"}

        # Pipeline with .pipe()
        base = RunnableLambda(lambda x: {"value": x, "double": x * 2})
        add_square = RunnableLambda(lambda data: {**data, "square": data["value"] ** 2})
        pipeline = base.pipe(add_square)

        result = pipeline.invoke(3)
        assert result == {"value": 3, "double": 6, "square": 9}

    def test_runnable_passthrough(self):
        """Test RunnablePassthrough functionality."""
        # Simple passthrough
        passthrough = RunnablePassthrough()
        test_input = {"a": 1, "b": 2}
        assert passthrough.invoke(test_input) == test_input

        # Passthrough with assign
        enhanced = RunnablePassthrough.assign(
            sum_ab=RunnableLambda(lambda data: data["a"] + data["b"]),
            product=RunnableLambda(lambda data: data["a"] * data["b"]),
        )

        result = enhanced.invoke({"a": 3, "b": 4})
        expected = {"a": 3, "b": 4, "sum_ab": 7, "product": 12}
        assert result == expected

    def test_runnable_parallel(self):
        """Test RunnableParallel functionality."""
        # Explicit RunnableParallel
        parallel = RunnableParallel(
            upper=RunnableLambda(lambda x: x["text"].upper()),
            length=RunnableLambda(lambda x: len(x["text"])),
        )

        result = parallel.invoke({"text": "hello"})
        assert result == {"upper": "HELLO", "length": 5}

        # Dict syntax
        parallel_dict = {
            "processed": RunnableLambda(lambda x: x["input"].title()),
            "char_count": RunnableLambda(lambda x: len(x["input"])),
        }

        result = RunnableParallel(parallel_dict).invoke({"input": "hello world"})
        assert result == {"processed": "Hello World", "char_count": 11}

    def test_runnable_assign(self):
        """Test RunnableAssign functionality."""
        # Basic assign
        assign = RunnableAssign(
            RunnableParallel(length=RunnableLambda(lambda d: len(d["text"])))
        )

        result = assign.invoke({"text": "hello"})
        assert result == {"text": "hello", "length": 5}

        # .assign() method
        base = RunnableLambda(lambda data: {"original": data["text"]})
        enhanced = base.assign(
            upper=RunnableLambda(lambda data: data["original"].upper()),
            length=RunnableLambda(lambda data: len(data["original"])),
        )

        result = enhanced.invoke({"text": "test"})
        assert result == {"original": "test", "upper": "TEST", "length": 4}

    def test_runnable_pick(self):
        """Test RunnablePick functionality."""
        # Basic pick
        test_input = {"a": 1, "b": 2, "c": 3, "d": 4}
        pick = RunnablePick(["a", "c"])
        result = pick.invoke(test_input)
        assert result == {"a": 1, "c": 3}

        # .pick() method
        multi_output = RunnableParallel(
            text=RunnableLambda(lambda x: x["input"].upper()),
            length=RunnableLambda(lambda x: len(x["input"])),
            reversed=RunnableLambda(lambda x: x["input"][::-1]),
        )

        filtered = multi_output.pick(["text", "length"])
        result = filtered.invoke({"input": "hello"})
        assert result == {"text": "HELLO", "length": 5}

    def test_runnable_each(self):
        """Test RunnableEach functionality."""
        # Basic each
        upper_each = RunnableEach(bound=RunnableLambda(lambda s: s.upper()))
        result = upper_each.invoke(["hello", "world"])
        assert result == ["HELLO", "WORLD"]

        # .map() method
        processor = RunnableLambda(lambda s: {"original": s, "length": len(s)})
        mapped = processor.map()
        result = mapped.invoke(["hi", "test"])
        assert result == [
            {"original": "hi", "length": 2},
            {"original": "test", "length": 4},
        ]

    def test_runnable_branch(self):
        """Test RunnableBranch functionality."""
        branch = RunnableBranch(
            (lambda s: len(s) > 5, RunnableLambda(lambda s: "LONG")),
            (lambda s: s.isupper(), RunnableLambda(lambda s: "UPPER")),
            RunnableLambda(lambda s: "DEFAULT"),
        )

        assert branch.invoke("HELLO") == "UPPER"
        assert branch.invoke("hello world") == "LONG"
        assert branch.invoke("hi") == "DEFAULT"

    def test_runnable_retry(self):
        """Test RunnableRetry functionality."""
        attempts = {"count": 0}

        def flaky_function(_):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise ValueError(f"Attempt {attempts['count']} failed")
            return f"Success after {attempts['count']} attempts"

        base = RunnableLambda(flaky_function)

        # Test .with_retry() method
        robust = base.with_retry(
            retry_if_exception_type=(ValueError,), stop_after_attempt=5
        )

        result = robust.invoke(None)
        assert "Success after 3 attempts" in result
        assert attempts["count"] == 3

        # Reset for explicit class test
        attempts["count"] = 0

        # Test explicit RunnableRetry
        retry_runnable = RunnableRetry(
            bound=base, retry_exception_types=(ValueError,), max_attempt_number=5
        )

        result = retry_runnable.invoke(None)
        assert "Success after 3 attempts" in result

    def test_runnable_fallbacks(self):
        """Test RunnableWithFallbacks functionality."""
        # Primary that always fails
        primary = RunnableLambda(
            lambda _: (_ for _ in ()).throw(RuntimeError("Primary failed"))
        )
        fallback = RunnableLambda(lambda _: "Fallback response")

        # Test .with_fallbacks() method
        safe = primary.with_fallbacks([fallback], exceptions_to_handle=(RuntimeError,))
        result = safe.invoke(None)
        assert result == "Fallback response"

        # Test explicit class
        safe_explicit = RunnableWithFallbacks(
            runnable=primary, fallbacks=[fallback], exceptions_to_handle=(RuntimeError,)
        )
        result = safe_explicit.invoke(None)
        assert result == "Fallback response"

    def test_runnable_configurable_fields(self):
        """Test RunnableConfigurableFields functionality."""
        # Mock model with configurable fields
        mock_model = MagicMock()

        # Create a more realistic mock that properly handles configurable_fields
        configured_mock = MagicMock()
        configured_mock.invoke.return_value = "configured response"
        mock_model.configurable_fields.return_value = configured_mock

        # Test .configurable_fields() method
        configured = mock_model.configurable_fields(
            temperature=ConfigurableField(id="temp", name="Temperature")
        )

        # Should be able to call with config
        result = configured.invoke(
            {"input": "test"}, config={"configurable": {"temp": 0.5}}
        )
        assert result == "configured response"


class TestLangGraphIntegration:
    """Test LangGraph integration examples."""

    def test_basic_state_graph(self):
        """Test basic StateGraph construction and compilation."""

        class TestState(TypedDict):
            question: str
            messages: Annotated[list[AnyMessage], add_messages]

        def test_node(state: TestState):
            return {"messages": [AIMessage(content="Test response")]}

        # Create and compile graph
        graph = StateGraph(TestState)
        graph.add_node("test", test_node)
        graph.add_edge(START, "test")
        graph.add_edge("test", END)

        memory = MemorySaver()
        app = graph.compile(checkpointer=memory)

        # Verify it's a Runnable
        assert hasattr(app, "invoke")
        assert hasattr(app, "batch")
        assert hasattr(app, "stream")

        # Test invocation
        result = app.invoke(
            {"question": "test question", "messages": [HumanMessage("test")]},
            config={"configurable": {"thread_id": "test"}},
        )

        assert "question" in result
        assert "messages" in result
        assert len(result["messages"]) >= 1


class TestMessageHistory:
    """Test message history functionality."""

    def test_chat_message_history(self):
        """Test ChatMessageHistory basic functionality."""
        history = ChatMessageHistory()

        # Should start empty
        assert len(history.messages) == 0

        # Add messages
        history.add_user_message("Hello")
        history.add_ai_message("Hi there!")

        assert len(history.messages) == 2
        assert history.messages[0].content == "Hello"
        assert history.messages[1].content == "Hi there!"

    def test_runnable_with_message_history_setup(self):
        """Test RunnableWithMessageHistory setup (without actual LLM calls)."""
        # Mock chain
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "Response"

        # Memory store
        store = {}

        def get_session_history(session_id: str) -> ChatMessageHistory:
            if session_id not in store:
                store[session_id] = ChatMessageHistory()
            return store[session_id]

        # Create history-enabled chain
        chain_with_history = RunnableWithMessageHistory(
            mock_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        # Verify it's properly constructed
        assert hasattr(chain_with_history, "invoke")

        # Test that session history is created
        config = {"configurable": {"session_id": "test123"}}
        chain_with_history.invoke({"input": "test"}, config=config)

        # Should have created session history
        assert "test123" in store
        assert isinstance(store["test123"], ChatMessageHistory)


@pytest.fixture(scope="session")
def setup_environment():
    """Setup test environment with temporary .env file if needed."""
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        # Create minimal .env for testing
        with open(env_file, "w") as f:
            f.write("ANTHROPIC_API_KEY=test_key_for_testing\n")
        return True
    return False


def test_script_imports():
    """Test that all required imports work correctly."""
    # This test ensures all imports in runnable.py are available
    try:
        from dotenv import load_dotenv
        from langchain_anthropic import ChatAnthropic
        from langchain_community.chat_message_histories import \
            ChatMessageHistory
        from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import (ConfigurableField,
                                              RunnableAssign, RunnableBranch,
                                              RunnableLambda, RunnableParallel,
                                              RunnablePassthrough,
                                              RunnablePick, RunnableSequence,
                                              RunnableWithFallbacks,
                                              RunnableWithMessageHistory)
        from langchain_core.runnables.base import RunnableEach
        from langchain_core.runnables.configurable import \
            RunnableConfigurableFields
        from langchain_core.runnables.retry import RunnableRetry
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.graph import END, START, StateGraph
        from langgraph.graph.message import add_messages
        from typing_extensions import TypedDict

        # If we get here, all imports succeeded
        assert True
    except ImportError as e:
        pytest.fail(f"Import failed: {e}")


def test_mode_order_consistency():
    """Test that the mode order in choices matches the learning progression."""
    expected_order = [
        # Foundation
        "basic",
        "sequence",
        "lambda",
        "passthrough",
        # Data Operations
        "parallel",
        "assign",
        "pick",
        "each",
        # Control Flow
        "branch",
        "retry",
        "fallbacks",
        # Advanced Features
        "history",
        "configurable",
        "langgraph",
    ]

    # Read the actual choices from runnable_api (single source of truth)
    from runnable_api import MODES as api_modes

    assert list(api_modes) == expected_order


if __name__ == "__main__":
    # Run tests if called directly
    pytest.main([__file__, "-v"])
