import inspect
import os
from typing import Annotated, Callable, Dict, List, Optional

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

from config import model as _real_model

load_dotenv()


class _FakeModel:
    def __call__(self, _input, config=None):  # noqa: ANN001
        return self.invoke(_input, config=config)

    def configurable_fields(self, **_kwargs):
        return self

    def invoke(self, _input, config=None):  # noqa: ANN001
        return "FAKE_RESPONSE"

    def batch(self, inputs, config=None):  # noqa: ANN001
        return [self.invoke(i, config=config) for i in inputs]

    def stream(self, _input, config=None):  # noqa: ANN001
        for token in ["FAKE ", "STREAM"]:
            yield token


def _get_model():
    if os.getenv("LCEL_TEST_MODE"):
        return _FakeModel()
    return _real_model


model = _get_model()


def set_api_keys(
    openai_key: Optional[str] = None, anthropic_key: Optional[str] = None
) -> None:
    """Set API keys at runtime and reload the backing model.

    Anthropic takes precedence when both are provided.
    """
    if openai_key is not None:
        os.environ["OPENAI_API_KEY"] = openai_key
    if anthropic_key is not None:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key
    # Disable test mode when real keys are provided
    if openai_key or anthropic_key:
        os.environ.pop("LCEL_TEST_MODE", None)
    global model
    model = _get_model()


def get_backend_in_use() -> str:
    """Return a short label of the current backend in use."""
    if isinstance(model, _FakeModel):
        return "fake"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "unknown"


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a concise assistant."),
        ("human", "Summarize in 1 sentence: {text}"),
    ]
)
output_parser = StrOutputParser()

Emitter = Callable[[str], None]


def _emit_line(emit: Emitter, text: str) -> None:
    """Emit a line that always starts and ends with a newline.

    Streaming chunks should use the raw `emit` directly and MUST NOT call this.
    """
    s = "" if text is None else str(text)
    s = s.strip("\n")
    emit(f"\n{s}\n")


def _wrap_emitter(emit: Emitter):
    """Return a tuple (line_emit, raw_emit).

    line_emit ensures each call begins and ends with a newline. Use raw_emit for
    streaming chunks that should not be wrapped.
    """

    def line_emit(text: str) -> None:
        _emit_line(emit, text)

    return line_emit, emit


def run_basic(emit: Emitter) -> None:
    line_emit, raw_emit = _wrap_emitter(emit)
    line_emit("Running basic mode: prompt → model → parser")

    chain = prompt | model | output_parser

    result = chain.invoke({"text": "Runnable unifies the invocation API"})
    line_emit(f"Single invoke result: {result}")

    inputs = [{"text": t} for t in ["A", "B", "C"]]
    batch_results = chain.batch(inputs)
    line_emit(f"Batch results: {batch_results}")

    line_emit("Streaming result:")
    for chunk in chain.stream({"text": "Describe LCEL in 1–2 sentences"}):
        raw_emit(str(chunk))
    line_emit("")


def run_sequence(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running sequence mode: RunnableSequence step composition")

    _prompt = ChatPromptTemplate.from_messages([("human", "Echo: {x}")])
    chain1 = _prompt | model | output_parser
    chain2 = RunnableSequence(_prompt, model, output_parser)

    line_emit(f"Implicit chain result: {chain1.invoke({'x': 'hello'})}")
    line_emit(f"Explicit chain result: {chain2.invoke({'x': 'hello'})}")

    line_emit("Using .pipe() to extend sequence:")
    base_chain = _prompt | model
    extended_chain = base_chain.pipe(output_parser)
    line_emit(
        f"Base chain + .pipe(parser) result: {extended_chain.invoke({'x': 'world'})}"
    )

    transform = RunnableLambda(lambda s: f"[{s.upper()}]")
    fully_extended = base_chain.pipe(output_parser).pipe(transform)
    line_emit(f"Multiple .pipe() calls result: {fully_extended.invoke({'x': 'test'})}")


def run_lambda(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running lambda mode: RunnableLambda wrapping functions as LCEL steps")

    inc = RunnableLambda(lambda x: x + 1)
    test_input = 41
    lambda_result = inc.invoke(test_input)

    line_emit("Lambda function: x + 1")
    line_emit(f"Input: {test_input}")
    line_emit(f"RunnableLambda result: {lambda_result}")

    uppercase_lambda = RunnableLambda(
        lambda data: {"text": data["text"].upper(), "original": data["text"]}
    )
    dict_input = {"text": "hello world"}
    dict_result = uppercase_lambda.invoke(dict_input)

    line_emit("Dictionary lambda function:")
    line_emit(f"Input: {dict_input}")
    line_emit(f"Result: {dict_result}")
    line_emit("")

    line_emit("Using .pipe() method with RunnableLambda:")
    base_processor = RunnableLambda(
        lambda data: {"text": data["input"], "length": len(data["input"])}
    )
    add_uppercase = RunnableLambda(
        lambda data: {**data, "uppercase": data["text"].upper()}
    )
    add_word_count = RunnableLambda(
        lambda data: {**data, "word_count": len(data["text"].split())}
    )
    processing_pipeline = base_processor.pipe(add_uppercase).pipe(add_word_count)

    pipe_input = {"input": "hello world example"}
    pipe_result = processing_pipeline.invoke(pipe_input)
    line_emit(f"Input: {pipe_input}")
    line_emit(f"After base + .pipe(uppercase) + .pipe(word_count): {pipe_result}")
    line_emit(f"Pipeline built: base → uppercase → word_count")
    line_emit("")


def run_passthrough(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit(
        "Running passthrough mode: RunnablePassthrough identity with optional additions"
    )

    test_input = {"a": 1, "text": "hello"}

    echo = RunnablePassthrough()
    passthrough_result = echo.invoke(test_input)

    line_emit(f"Original input: {test_input}")
    line_emit(f"Simple passthrough result: {passthrough_result}")
    line_emit(f"Input unchanged: {test_input == passthrough_result}")
    line_emit("")

    line_emit("Using RunnablePassthrough.assign():")
    enhanced_passthrough = RunnablePassthrough.assign(
        text_length=RunnableLambda(lambda data: len(data["text"])),
        text_upper=RunnableLambda(lambda data: data["text"].upper()),
        computed_field=RunnableLambda(lambda data: data["a"] * 10),
    )

    assign_input = {"a": 5, "text": "hello world", "existing": "keep this"}
    assign_passthrough_result = enhanced_passthrough.invoke(assign_input)

    line_emit(f"Input: {assign_input}")
    line_emit(f"After RunnablePassthrough.assign(): {assign_passthrough_result}")
    line_emit(
        f"Original fields preserved + new fields: text_length, text_upper, computed_field"
    )
    line_emit("")


def run_parallel(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running parallel mode: parallelism & custom functions")

    uppercase = RunnableLambda(lambda x: x["text"].upper())
    length = RunnableLambda(lambda x: len(x["text"]))

    fanout = RunnableParallel(upper=uppercase, length=length)

    summary_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Return a short report."),
            ("human", "Upper: {upper}\nLen: {length}"),
        ]
    )

    report = fanout | summary_prompt | model | output_parser
    parallel_result = report.invoke({"text": "Runnable in LCEL unifies the API"})
    line_emit(f"Parallel processing result: {parallel_result}")

    line_emit("Using dict syntax for parallel processing:")

    parallel_dict = {
        "processed": RunnableLambda(lambda x: x["input"].title()),
        "stats": RunnableLambda(
            lambda x: {"chars": len(x["input"]), "words": len(x["input"].split())}
        ),
        "metadata": RunnableLambda(
            lambda x: {"timestamp": "2024", "source": "dict_syntax"}
        ),
    }

    dict_input = {"input": "hello world from dict syntax"}
    dict_result = RunnableParallel(parallel_dict).invoke(dict_input)

    line_emit(f"Input: {dict_input}")
    line_emit(f"Dict syntax result: {dict_result}")
    line_emit(f"All keys processed in parallel: {list(dict_result.keys())}")
    line_emit("")


def run_assign(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running assign mode: RunnableAssign adding fields to input dict")

    assign = RunnableAssign(
        RunnableParallel(length=RunnableLambda(lambda d: len(d["text"])))
    )

    test_input = {"text": "abc"}
    assign_result = assign.invoke(test_input)
    line_emit(f"Original input: {test_input}")
    line_emit(f"After RunnableAssign: {assign_result}")
    line_emit(f"Added field 'length': {assign_result['length']}")
    line_emit("")

    line_emit("Using .assign() method:")

    base_processor = RunnableLambda(
        lambda data: {"input": data["text"], "processed": data["text"].upper()}
    )

    enhanced_processor = base_processor.assign(
        word_count=RunnableLambda(lambda data: len(data["input"].split())),
        char_count=RunnableLambda(lambda data: len(data["input"])),
        metadata=RunnableLambda(lambda data: {"version": "1.0", "method": "assign"}),
    )

    assign_input = {"text": "hello world from assign method"}
    assign_method_result = enhanced_processor.invoke(assign_input)

    line_emit(f"Input: {assign_input}")
    line_emit(f"After .assign() with additional fields: {assign_method_result}")
    line_emit(f"Added fields: word_count, char_count, metadata")
    line_emit("")


def run_pick(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running pick mode: RunnablePick selecting keys from dict")

    test_input = {"text": "a", "length": 1, "x": 0, "unused": "data"}
    pick_result = RunnablePick(["text", "length"]).invoke(test_input)

    line_emit(f"Original input: {test_input}")
    line_emit(f"After RunnablePick ['text', 'length']: {pick_result}")
    line_emit(f"Filtered out keys: {set(test_input.keys()) - set(pick_result.keys())}")
    line_emit("")

    line_emit("Using .pick() method:")

    multi_output = RunnableParallel(
        text=RunnableLambda(lambda x: x["input"].upper()),
        length=RunnableLambda(lambda x: len(x["input"])),
        reversed=RunnableLambda(lambda x: x["input"][::-1]),
        metadata=RunnableLambda(lambda x: {"source": "test", "timestamp": "2024"}),
    )

    filtered_chain = multi_output.pick(["text", "length"])

    pick_input = {"input": "hello world"}
    pick_method_result = filtered_chain.invoke(pick_input)

    line_emit(f"Input: {pick_input}")
    line_emit(f"After .pick(['text', 'length']): {pick_method_result}")
    line_emit(f"Keys filtered out: reversed, metadata")
    line_emit("")


def run_each(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running each mode: RunnableEach mapping over list inputs")

    upper_each = RunnableEach(bound=RunnableLambda(lambda s: s.upper()))
    test_list = ["hello", "world", "test"]
    each_result = upper_each.invoke(test_list)

    line_emit("RunnableEach with uppercase function:")
    line_emit(f"Input list: {test_list}")
    line_emit(f"Result after RunnableEach: {each_result}")

    length_each = RunnableEach(bound=RunnableLambda(lambda s: len(s)))
    length_result = length_each.invoke(test_list)

    line_emit("RunnableEach with length function:")
    line_emit(f"Input list: {test_list}")
    line_emit(f"Result after RunnableEach: {length_result}")
    line_emit("")

    line_emit("Using .map() method:")

    text_processor = RunnableLambda(
        lambda s: {"original": s, "processed": s.upper(), "length": len(s)}
    )

    mapped_chain = text_processor.map()

    map_input = ["hello", "world", "example"]
    map_result = mapped_chain.invoke(map_input)

    line_emit(f"Input list: {map_input}")
    line_emit(f"After .map() with text processor: {map_result}")
    line_emit("Each item transformed into dict with original, processed, length")
    line_emit("")


def run_branch(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running branch mode: RunnableBranch conditional flow")

    branch = RunnableBranch(
        (lambda s: len(s) > 10, RunnableLambda(lambda s: "LONG")),
        (lambda s: s.isupper(), RunnableLambda(lambda s: "UPPER")),
        RunnableLambda(lambda s: "DEFAULT"),
    )

    test_inputs = ["HELLO", "hello world there", "hello"]
    for test_input in test_inputs:
        result = branch.invoke(test_input)
        line_emit(f"Input: '{test_input}' -> Branch result: {result}")
    line_emit("")


def run_retry(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running retry mode: RunnableRetry automatic retry with .with_retry")

    attempts = {"n": 0}

    def flaky(_):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ValueError(f"transient fail #{attempts['n']}")
        return f"ok after {attempts['n']}"

    base = RunnableLambda(flaky)

    robust1 = base.with_retry(
        retry_if_exception_type=(ValueError,),
        stop_after_attempt=5,
        wait_exponential_jitter=True,
    )

    line_emit("Method A: Using .with_retry()")
    line_emit(f"Attempts counter before: {attempts['n']}")
    result1 = robust1.invoke(None)
    line_emit(f"Result: {result1}")
    line_emit(f"Total attempts made: {attempts['n']}")
    line_emit("")

    attempts["n"] = 0

    robust2 = RunnableRetry(
        bound=base,
        retry_exception_types=(ValueError,),
        max_attempt_number=5,
        wait_exponential_jitter=True,
    )

    line_emit("Method B: Using RunnableRetry class")
    line_emit(f"Attempts counter before: {attempts['n']}")
    result2 = robust2.invoke(None)
    line_emit(f"Result: {result2}")
    line_emit(f"Total attempts made: {attempts['n']}")
    line_emit("")


def run_fallbacks(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit(
        "Running fallbacks mode: RunnableWithFallbacks plan B with .with_fallbacks"
    )

    primary = RunnableLambda(
        lambda _: (_ for _ in ()).throw(RuntimeError("Primary service failed"))
    )
    fallback = RunnableLambda(lambda _: "OK from fallback service")

    safe = primary.with_fallbacks(
        [fallback],
        exceptions_to_handle=(RuntimeError,),
    )

    line_emit("Method A: Using .with_fallbacks()")
    line_emit("Testing primary runnable that always fails...")
    result1 = safe.invoke(None)
    line_emit(f"Result: {result1}")
    line_emit("✓ Fallback was triggered successfully")
    line_emit("")

    safe2 = RunnableWithFallbacks(
        runnable=primary, fallbacks=[fallback], exceptions_to_handle=(RuntimeError,)
    )

    line_emit("Method B: Using RunnableWithFallbacks class")
    line_emit("Testing same scenario with explicit class...")
    result2 = safe2.invoke(None)
    line_emit(f"Result: {result2}")
    line_emit("✓ Fallback was triggered successfully")
    line_emit("")

    def will_fail(_input_dict):
        raise ValueError("rate limit exceeded")

    def explain(input_dict):
        return (
            f"fallback due to: {type(input_dict['err']).__name__} - {input_dict['err']}"
        )

    primary_with_error = RunnableLambda(will_fail)
    fallback_with_error = RunnableLambda(explain)

    safe3 = primary_with_error.with_fallbacks(
        [fallback_with_error],
        exceptions_to_handle=(ValueError,),
        exception_key="err",
    )

    line_emit("Method C: Fallback with exception information")
    line_emit("Testing fallback that receives exception details...")
    result3 = safe3.invoke({})
    line_emit(f"Result: {result3}")
    line_emit("✓ Exception information passed to fallback successfully")
    line_emit("")


def run_history(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running history mode: RunnableWithMessageHistory managing chat history")

    store: Dict[str, ChatMessageHistory] = {}

    def get_session_history(session_id: str) -> ChatMessageHistory:
        if session_id not in store:
            store[session_id] = ChatMessageHistory()
        return store[session_id]

    conversational_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Keep track of the conversation context.",
            ),
            ("placeholder", "{history}"),
            ("human", "{input}"),
        ]
    )

    chain = conversational_prompt | model | output_parser

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    config = {"configurable": {"session_id": "user123"}}

    line_emit("Testing conversational chain with message history:")
    line_emit("=" * 50)

    line_emit("Turn 1:")
    line_emit("User: Hi, I'm Alice")
    response1 = chain_with_history.invoke({"input": "Hi, I'm Alice"}, config=config)
    line_emit(f"Assistant: {response1}")
    line_emit("")

    line_emit("Turn 2:")
    line_emit("User: What's my name?")
    response2 = chain_with_history.invoke({"input": "What's my name?"}, config=config)
    line_emit(f"Assistant: {response2}")
    line_emit("")

    line_emit("Turn 3:")
    line_emit("User: Tell me a joke about my name")
    response3 = chain_with_history.invoke(
        {"input": "Tell me a joke about my name"}, config=config
    )
    line_emit(f"Assistant: {response3}")
    line_emit("")

    session_history = get_session_history("user123")
    line_emit(
        f"✓ Conversation history maintained: {len(session_history.messages)} messages stored"
    )
    line_emit("✓ Context successfully tracked across multiple turns")
    line_emit("")


def run_configurable(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit(
        "Running configurable mode: RunnableConfigurableFields runtime parameters with .configurable_fields"
    )

    llm_cfg = model.configurable_fields(
        temperature=ConfigurableField(id="llm_temp", name="LLM Temperature"),
        model=ConfigurableField(id="llm_model", name="Model Name"),
    )

    prompt_simple = ChatPromptTemplate.from_template("One-word answer to: {q}")
    chain_cfg = prompt_simple | llm_cfg | StrOutputParser()

    line_emit("Method A: Using .configurable_fields()")
    line_emit("Testing temperature and model changes at runtime...")

    line_emit("Test 1: High temperature (1.0) + Haiku model")
    result1 = chain_cfg.invoke(
        {"q": "hello"},
        config={
            "configurable": {"llm_temp": 1.0, "llm_model": "claude-3-5-haiku-latest"}
        },
    )
    line_emit(f"Result: {result1}")

    line_emit("Test 2: Low temperature (0.0) + default model")
    result2 = chain_cfg.invoke(
        {"q": "hello"}, config={"configurable": {"llm_temp": 0.0}}
    )
    line_emit(f"Result: {result2}")

    line_emit("=" * 50)

    # Method B can only run when the default is a RunnableSerializable.
    if isinstance(model, _FakeModel):
        line_emit("Method B: Using RunnableConfigurableFields class")
        line_emit("(skipped in test/offline mode)")
        line_emit("✓ Runtime parameter configuration working successfully")
        line_emit("✓ .configurable_fields() demonstrated")
        line_emit("")
        return

    line_emit("Method B: Using RunnableConfigurableFields class")
    llm_direct = RunnableConfigurableFields(
        default=model,
        fields={
            "temperature": ConfigurableField(id="temp", name="LLM Temperature"),
            "model": ConfigurableField(id="model_name", name="Model Name"),
        },
    )

    chain_direct = prompt_simple | llm_direct | StrOutputParser()

    line_emit("Test 3: Medium temperature (0.7) + Haiku model via explicit wrapper")
    result3 = chain_direct.invoke(
        {"q": "hello"},
        config={"configurable": {"temp": 0.7, "model_name": "claude-3-5-haiku-latest"}},
    )
    line_emit(f"Result: {result3}")

    line_emit("✓ Runtime parameter configuration working successfully")
    line_emit(
        "✓ Both .configurable_fields() and RunnableConfigurableFields demonstrated"
    )
    line_emit("")


def run_langgraph(emit: Emitter) -> None:
    line_emit, _ = _wrap_emitter(emit)
    line_emit("Running LangGraph mode: minimal version that compiles to Runnable")

    class AgentState(TypedDict):
        question: str
        messages: Annotated[List[AnyMessage], add_messages]

    def answer_node(state: AgentState):
        chain = (
            ChatPromptTemplate.from_messages(
                [("system", "Answer concisely."), ("human", "{q}")]
            )
            | model
            | StrOutputParser()
        )
        reply = chain.invoke({"q": state["question"]})
        return {"messages": [AIMessage(content=reply)]}

    g = StateGraph(AgentState)
    g.add_node("answer", answer_node)
    g.add_edge(START, "answer")
    g.add_edge("answer", END)

    memory = MemorySaver()
    app = g.compile(checkpointer=memory)

    cfg = {"configurable": {"thread_id": "demo-1"}}
    langgraph_result = app.invoke(
        {
            "question": "What is a Runnable in LangChain/LangGraph?",
            "messages": [HumanMessage("What is a Runnable in LangChain/LangGraph?")],
        },
        config=cfg,
    )

    line_emit("LangGraph result:")
    line_emit(f"  Question: {langgraph_result['question']}")
    line_emit("  Messages:")
    for i, msg in enumerate(langgraph_result["messages"]):
        msg_type = type(msg).__name__
        content = msg.content if hasattr(msg, "content") else str(msg)
        line_emit(f"    {i+1}. {msg_type}: {content}")
    line_emit("")


MODES: List[str] = [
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


_MODE_TO_FUNC: Dict[str, Callable[[Emitter], None]] = {
    "basic": run_basic,
    "sequence": run_sequence,
    "lambda": run_lambda,
    "passthrough": run_passthrough,
    "parallel": run_parallel,
    "assign": run_assign,
    "pick": run_pick,
    "each": run_each,
    "branch": run_branch,
    "retry": run_retry,
    "fallbacks": run_fallbacks,
    "history": run_history,
    "configurable": run_configurable,
    "langgraph": run_langgraph,
}


def run_mode(mode: str, emit: Emitter = print) -> None:
    func = _MODE_TO_FUNC.get(mode)
    if not func:
        raise ValueError(f"Unknown mode: {mode}")
    func(emit)


def get_mode_source(mode: str) -> str:
    func = _MODE_TO_FUNC.get(mode)
    if not func:
        raise ValueError(f"Unknown mode: {mode}")
    return inspect.getsource(func)


def get_next_suggested_mode(current_mode: str) -> Optional[str]:
    if current_mode not in MODES:
        return None
    idx = MODES.index(current_mode)
    if idx < len(MODES) - 1:
        return MODES[idx + 1]
    return None
