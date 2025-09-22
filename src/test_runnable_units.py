#!/usr/bin/env python3
"""
Lightweight unit tests for LCEL components.
These tests focus on individual component functionality without external dependencies.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
# Core imports for testing
from langchain_core.runnables import (RunnableBranch, RunnableLambda,
                                      RunnableParallel, RunnablePassthrough,
                                      RunnablePick, RunnableSequence)
from langchain_core.runnables.base import RunnableEach


def _enable_fake_model_env(monkeypatch=None):
    import os as _os

    if monkeypatch:
        monkeypatch.setenv("LCEL_TEST_MODE", "1")
    else:
        _os.environ.setdefault("LCEL_TEST_MODE", "1")


class TestLCELBasics:
    """Test basic LCEL component functionality."""

    def test_runnable_lambda_simple(self):
        """Test simple RunnableLambda operations."""
        # Basic increment function
        inc = RunnableLambda(lambda x: x + 1)
        assert inc.invoke(5) == 6
        assert inc.invoke(0) == 1
        assert inc.invoke(-1) == 0

    def test_runnable_lambda_dict(self):
        """Test RunnableLambda with dictionary operations."""
        # Dictionary transformation
        transform = RunnableLambda(
            lambda data: {
                "original": data["text"],
                "upper": data["text"].upper(),
                "length": len(data["text"]),
            }
        )

        result = transform.invoke({"text": "hello world"})
        expected = {"original": "hello world", "upper": "HELLO WORLD", "length": 11}
        assert result == expected

    def test_runnable_lambda_pipe(self):
        """Test RunnableLambda pipe functionality."""
        # Create pipeline
        step1 = RunnableLambda(lambda x: {"value": x, "doubled": x * 2})
        step2 = RunnableLambda(lambda data: {**data, "squared": data["value"] ** 2})

        pipeline = step1.pipe(step2)
        result = pipeline.invoke(3)

        expected = {"value": 3, "doubled": 6, "squared": 9}
        assert result == expected

    def test_runnable_passthrough(self):
        """Test RunnablePassthrough functionality."""
        passthrough = RunnablePassthrough()

        # Test simple passthrough
        test_data = {"a": 1, "b": "test", "c": [1, 2, 3]}
        assert passthrough.invoke(test_data) == test_data

        # Test with different data types
        assert passthrough.invoke("string") == "string"
        assert passthrough.invoke(42) == 42
        assert passthrough.invoke([1, 2, 3]) == [1, 2, 3]

    def test_runnable_passthrough_assign(self):
        """Test RunnablePassthrough.assign functionality."""
        enhanced = RunnablePassthrough.assign(
            sum_val=RunnableLambda(lambda data: data["a"] + data["b"]),
            product=RunnableLambda(lambda data: data["a"] * data["b"]),
            text_info=RunnableLambda(lambda data: f"a={data['a']}, b={data['b']}"),
        )

        result = enhanced.invoke({"a": 3, "b": 4, "other": "preserved"})
        expected = {
            "a": 3,
            "b": 4,
            "other": "preserved",
            "sum_val": 7,
            "product": 12,
            "text_info": "a=3, b=4",
        }
        assert result == expected

    def test_runnable_parallel_explicit(self):
        """Test explicit RunnableParallel functionality."""
        parallel = RunnableParallel(
            length=RunnableLambda(lambda x: len(x["text"])),
            upper=RunnableLambda(lambda x: x["text"].upper()),
            words=RunnableLambda(lambda x: x["text"].split()),
            char_count=RunnableLambda(lambda x: len(x["text"].replace(" ", ""))),
        )

        result = parallel.invoke({"text": "hello world"})
        expected = {
            "length": 11,
            "upper": "HELLO WORLD",
            "words": ["hello", "world"],
            "char_count": 10,
        }
        assert result == expected

    def test_runnable_parallel_dict_syntax(self):
        """Test RunnableParallel with dict syntax."""
        parallel_dict = {
            "processed": RunnableLambda(lambda x: x["input"].title()),
            "stats": RunnableLambda(
                lambda x: {"chars": len(x["input"]), "words": len(x["input"].split())}
            ),
            "reversed": RunnableLambda(lambda x: x["input"][::-1]),
        }

        parallel = RunnableParallel(parallel_dict)
        result = parallel.invoke({"input": "hello world"})

        expected = {
            "processed": "Hello World",
            "stats": {"chars": 11, "words": 2},
            "reversed": "dlrow olleh",
        }
        assert result == expected

    def test_runnable_pick_basic(self):
        """Test basic RunnablePick functionality."""
        pick = RunnablePick(["name", "age"])

        input_data = {
            "name": "Alice",
            "age": 30,
            "email": "alice@example.com",
            "phone": "123-456-7890",
            "address": "123 Main St",
        }

        result = pick.invoke(input_data)
        expected = {"name": "Alice", "age": 30}
        assert result == expected

    def test_runnable_pick_method(self):
        """Test .pick() method functionality."""
        # Create multi-output chain
        multi_output = RunnableParallel(
            name=RunnableLambda(lambda x: x["first"] + " " + x["last"]),
            initials=RunnableLambda(lambda x: x["first"][0] + x["last"][0]),
            first_length=RunnableLambda(lambda x: len(x["first"])),
            last_length=RunnableLambda(lambda x: len(x["last"])),
            full_length=RunnableLambda(lambda x: len(x["first"]) + len(x["last"])),
        )

        # Pick only specific outputs
        filtered = multi_output.pick(["name", "initials"])

        result = filtered.invoke({"first": "John", "last": "Doe"})
        expected = {"name": "John Doe", "initials": "JD"}
        assert result == expected

    def test_runnable_each_basic(self):
        """Test basic RunnableEach functionality."""
        # Test with uppercase transformation
        upper_each = RunnableEach(bound=RunnableLambda(lambda s: s.upper()))
        result = upper_each.invoke(["hello", "world", "test"])
        assert result == ["HELLO", "WORLD", "TEST"]

        # Test with length transformation
        length_each = RunnableEach(bound=RunnableLambda(lambda s: len(s)))
        result = length_each.invoke(["a", "hello", "world"])
        assert result == [1, 5, 5]

    def test_runnable_each_map_method(self):
        """Test .map() method functionality."""
        # Create processor for each item
        processor = RunnableLambda(
            lambda s: {
                "original": s,
                "upper": s.upper(),
                "length": len(s),
                "reversed": s[::-1],
            }
        )

        mapped = processor.map()
        result = mapped.invoke(["hi", "test", "world"])

        expected = [
            {"original": "hi", "upper": "HI", "length": 2, "reversed": "ih"},
            {"original": "test", "upper": "TEST", "length": 4, "reversed": "tset"},
            {"original": "world", "upper": "WORLD", "length": 5, "reversed": "dlrow"},
        ]
        assert result == expected

    def test_runnable_branch_conditions(self):
        """Test RunnableBranch conditional logic."""
        branch = RunnableBranch(
            # First condition: length > 10
            (lambda s: len(s) > 10, RunnableLambda(lambda s: "VERY_LONG")),
            # Second condition: starts with uppercase
            (lambda s: s[0].isupper(), RunnableLambda(lambda s: "CAPITALIZED")),
            # Third condition: contains numbers
            (
                lambda s: any(c.isdigit() for c in s),
                RunnableLambda(lambda s: "HAS_NUMBERS"),
            ),
            # Default case
            RunnableLambda(lambda s: "DEFAULT"),
        )

        # Test each condition
        assert branch.invoke("this is a very long string") == "VERY_LONG"
        assert branch.invoke("Hello") == "CAPITALIZED"
        assert branch.invoke("test123") == "HAS_NUMBERS"
        assert branch.invoke("hello") == "DEFAULT"

    def test_runnable_sequence_explicit(self):
        """Test explicit RunnableSequence construction."""
        step1 = RunnableLambda(lambda x: x * 2)
        step2 = RunnableLambda(lambda x: x + 10)
        step3 = RunnableLambda(lambda x: str(x))

        sequence = RunnableSequence(step1, step2, step3)
        result = sequence.invoke(5)

        # (5 * 2) + 10 = 20, then str(20) = "20"
        assert result == "20"

    def test_runnable_sequence_pipe_operator(self):
        """Test sequence construction with pipe operator."""
        step1 = RunnableLambda(lambda x: {"value": x, "doubled": x * 2})
        step2 = RunnableLambda(
            lambda data: {**data, "sum": data["value"] + data["doubled"]}
        )
        step3 = RunnableLambda(lambda data: data["sum"])

        # Test pipe operator
        chain = step1 | step2 | step3
        result = chain.invoke(7)

        # value=7, doubled=14, sum=21
        assert result == 21

    def test_prompt_template_basic(self):
        """Test basic ChatPromptTemplate functionality."""
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a helpful assistant."),
                ("human", "Tell me about {topic}"),
            ]
        )

        result = prompt.invoke({"topic": "Python"})

        # Check that messages are properly formatted
        assert len(result.messages) == 2
        assert result.messages[0].content == "You are a helpful assistant."
        assert result.messages[1].content == "Tell me about Python"

    def test_output_parser_basic(self):
        """Test basic StrOutputParser functionality."""
        parser = StrOutputParser()

        # Test with string input
        assert parser.invoke("test string") == "test string"

        # Test with actual message object
        from langchain_core.messages import AIMessage

        ai_message = AIMessage(content="parsed content")
        assert parser.invoke(ai_message) == "parsed content"


class TestComplexChains:
    """Test complex chain combinations."""

    def test_parallel_then_pick(self):
        """Test parallel processing followed by picking."""
        # Create parallel processing
        parallel = RunnableParallel(
            stats=RunnableLambda(
                lambda x: {"len": len(x["text"]), "words": len(x["text"].split())}
            ),
            formats=RunnableLambda(
                lambda x: {"upper": x["text"].upper(), "lower": x["text"].lower()}
            ),
            meta=RunnableLambda(
                lambda x: {"original": x["text"], "reversed": x["text"][::-1]}
            ),
        )

        # Pick only specific outputs
        chain = parallel.pick(["stats", "formats"])

        result = chain.invoke({"text": "Hello World"})
        expected = {
            "stats": {"len": 11, "words": 2},
            "formats": {"upper": "HELLO WORLD", "lower": "hello world"},
        }
        assert result == expected

    def test_passthrough_assign_pick(self):
        """Test passthrough with assign and pick."""
        # Start with passthrough assign
        enhanced = RunnablePassthrough.assign(
            word_count=RunnableLambda(lambda data: len(data["text"].split())),
            char_count=RunnableLambda(lambda data: len(data["text"])),
            upper_text=RunnableLambda(lambda data: data["text"].upper()),
        )

        # Then pick specific fields
        chain = enhanced.pick(["text", "word_count", "upper_text"])

        result = chain.invoke({"text": "hello world", "other": "data"})
        expected = {"text": "hello world", "word_count": 2, "upper_text": "HELLO WORLD"}
        assert result == expected

    def test_map_then_parallel(self):
        """Test mapping over list then parallel processing."""
        # First, process each item
        item_processor = RunnableLambda(lambda s: {"text": s, "length": len(s)})
        mapped = item_processor.map()

        # Then do parallel analysis on the list
        list_analyzer = RunnableParallel(
            count=RunnableLambda(lambda items: len(items)),
            total_length=RunnableLambda(
                lambda items: sum(item["length"] for item in items)
            ),
            avg_length=RunnableLambda(
                lambda items: sum(item["length"] for item in items) / len(items)
            ),
        )

        chain = mapped | list_analyzer
        result = chain.invoke(["hi", "hello", "world"])

        expected = {"count": 3, "total_length": 12, "avg_length": 4.0}  # 2 + 5 + 5
        assert result == expected


class TestEdgeCasesAndAdvanced:
    """Additional edge-case and advanced behavior tests."""

    def test_parallel_raises_when_branch_fails(self):
        """RunnableParallel should propagate exceptions from any branch."""
        from langchain_core.runnables import RunnableLambda, RunnableParallel

        parallel = RunnableParallel(
            ok=RunnableLambda(lambda x: x.get("text", "").upper()),
            fail=RunnableLambda(lambda x: x["missing_key"]),  # KeyError
        )

        with pytest.raises(KeyError):
            parallel.invoke({"text": "hello"})

    def test_pick_missing_keys_are_ignored(self):
        """Picking keys that don't exist should simply omit them (no error)."""
        from langchain_core.runnables import RunnablePick

        input_data = {"a": 1}
        picked = RunnablePick(["a", "b"]).invoke(input_data)
        assert picked == {"a": 1}

    def test_map_with_empty_list_returns_empty(self):
        """.map() over an empty list should return an empty list."""
        from langchain_core.runnables import RunnableLambda

        mapper = RunnableLambda(lambda s: s.upper()).map()
        assert mapper.invoke([]) == []

    def test_retry_stops_after_max_attempts_and_raises(self):
        """Verify retry stops after max attempts and re-raises the exception."""
        from langchain_core.runnables import RunnableLambda

        def always_fail(_):
            raise ValueError("boom")

        base = RunnableLambda(always_fail)
        robust = base.with_retry(
            retry_if_exception_type=(ValueError,),
            stop_after_attempt=2,
        )

        with pytest.raises(ValueError):
            robust.invoke(None)

    def test_fallback_with_exception_key(self):
        """Fallback receives the original exception under the provided key."""
        from langchain_core.runnables import RunnableLambda

        def primary(_):
            raise ValueError("rate limit exceeded")

        def fallback(payload):
            err = payload["err"]
            return f"Caught {type(err).__name__}: {err}"

        safe = RunnableLambda(primary).with_fallbacks(
            [RunnableLambda(fallback)],
            exceptions_to_handle=(ValueError,),
            exception_key="err",
        )

        result = safe.invoke({})
        assert result == "Caught ValueError: rate limit exceeded"

    def test_message_history_is_isolated_per_session(self):
        """Each session_id should maintain isolated histories."""
        from langchain_community.chat_message_histories import \
            ChatMessageHistory
        from langchain_core.runnables import (RunnableLambda,
                                              RunnableWithMessageHistory)

        store = {}

        def get_session_history(session_id: str) -> ChatMessageHistory:
            if session_id not in store:
                store[session_id] = ChatMessageHistory()
            return store[session_id]

        # Underlying runnable that doesn't depend on an LLM
        chain = RunnableLambda(lambda d: "ok")
        chat = RunnableWithMessageHistory(
            chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        chat.invoke({"input": "hi"}, config={"configurable": {"session_id": "s1"}})
        chat.invoke({"input": "hello"}, config={"configurable": {"session_id": "s2"}})
        chat.invoke({"input": "again"}, config={"configurable": {"session_id": "s1"}})

        assert "s1" in store and "s2" in store
        assert len(store["s1"].messages) != 0 and len(store["s2"].messages) != 0
        # s1 should have more messages than s2 (two turns vs one)
        assert len(store["s1"].messages) > len(store["s2"].messages)

    def test_sequence_pipe_appends_in_order(self):
        """.pipe() should append steps and maintain execution order."""
        from langchain_core.runnables import RunnableLambda, RunnableSequence

        step1 = RunnableLambda(lambda x: x * 2)
        step2 = RunnableLambda(lambda x: x + 3)
        seq = RunnableSequence(step1, step2)

        step3 = RunnableLambda(lambda x: str(x))
        extended = seq.pipe(step3)

        assert isinstance(extended, RunnableSequence)
        assert len(extended.steps) == 3
        assert extended.invoke(5) == "13"  # (5*2)+3 -> 13 -> "13"

    def test_passthrough_assign_preserves_original_fields(self):
        """Validate passthrough.assign preserves all original fields and adds new ones."""
        from langchain_core.runnables import (RunnableLambda,
                                              RunnablePassthrough)

        enhanced = RunnablePassthrough.assign(
            upper=RunnableLambda(lambda d: d["text"].upper()),
            length=RunnableLambda(lambda d: len(d["text"])),
        )

        result = enhanced.invoke({"text": "hello", "keep": True})
        assert result["text"] == "hello"
        assert result["keep"] is True
        assert result["upper"] == "HELLO"
        assert result["length"] == 5

    def test_langgraph_memory_persists_across_invocations(self):
        """MemorySaver should persist graph state across invocations for same thread_id."""
        from typing import Annotated

        from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.graph import END, START, StateGraph
        from langgraph.graph.message import add_messages
        from typing_extensions import TypedDict

        class S(TypedDict):
            messages: Annotated[list[AnyMessage], add_messages]

        def node(state: S):
            return {
                "messages": [AIMessage(content="hi")]
            }  # append one message each run

        g = StateGraph(S)
        g.add_node("n", node)
        g.add_edge(START, "n")
        g.add_edge("n", END)

        app = g.compile(checkpointer=MemorySaver())
        cfg = {"configurable": {"thread_id": "t1"}}

        # First run
        out1 = app.invoke({"messages": [HumanMessage("hello")]}, config=cfg)
        assert len(out1["messages"]) >= 2  # human + ai

        # Second run, memory should add another ai message
        out2 = app.invoke({"messages": [HumanMessage("hello")]}, config=cfg)
        assert len(out2["messages"]) > len(out1["messages"])  # grew due to memory


if __name__ == "__main__":
    # Run tests if called directly
    pytest.main([__file__, "-v"])
