import argparse
from typing import Annotated

from dotenv import load_dotenv
from config import model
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

load_dotenv()

parser = argparse.ArgumentParser(
    description="LangChain LCEL examples",
    formatter_class=argparse.RawTextHelpFormatter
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
    help=("Run mode (ordered by learning progression):\n"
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
          "  'langgraph' - LangGraph StateGraph minimal version"),
)
args = parser.parse_args()

from runnable_api import run_mode
run_mode(args.mode, emit=print)
import sys
sys.exit(0)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a concise assistant."),
        ("human", "Summarize in 1 sentence: {text}"),
    ]
)

output_parser = StrOutputParser()

# =============================================================================
# FOUNDATION (Essential LCEL)
# =============================================================================

if args.mode == "basic":
    # LCEL: prompt → model → parser
    print("Running basic mode: prompt → model → parser\n")

    chain = prompt | model | output_parser  # RunnableSequence

    result = chain.invoke({"text": "Runnable unifies the invocation API"})
    print(f"Single invoke result: {result}\n")

    # batch
    inputs = [{"text": t} for t in ["A", "B", "C"]]
    batch_results = chain.batch(inputs)
    print(f"Batch results: {batch_results}\n")

    # streaming
    print("Streaming result: ", end="")
    for chunk in chain.stream({"text": "Describe LCEL in 1–2 sentences"}):
        print(chunk, end="")
    print("\n")

elif args.mode == "sequence":
    # RunnableSequence - step composition (default chaining method)
    print("Running sequence mode: RunnableSequence step composition\n")

    # implicit
    prompt = ChatPromptTemplate.from_messages([("human", "Echo: {x}")])
    chain1 = prompt | model | output_parser
    # explicit
    chain2 = RunnableSequence(prompt, model, output_parser)

    print(f"Implicit chain result: {chain1.invoke({'x': 'hello'})}\n")
    print(f"Explicit chain result: {chain2.invoke({'x': 'hello'})}\n")

    # .pipe() method - extends a sequence by appending additional steps
    print("Using .pipe() to extend sequence:")
    base_chain = prompt | model
    extended_chain = base_chain.pipe(output_parser)

    print(f"Base chain + .pipe(parser) result: {extended_chain.invoke({'x': 'world'})}\n")

    # Multiple .pipe() calls
    transform = RunnableLambda(lambda s: f"[{s.upper()}]")
    fully_extended = base_chain.pipe(output_parser).pipe(transform)

    print(f"Multiple .pipe() calls result: {fully_extended.invoke({'x': 'test'})}\n")

elif args.mode == "lambda":
    # RunnableLambda - wrapping functions as LCEL steps
    print("Running lambda mode: RunnableLambda wrapping functions as LCEL steps\n")

    # Simple lambda function
    inc = RunnableLambda(lambda x: x + 1)
    test_input = 41
    lambda_result = inc.invoke(test_input)

    print(f"Lambda function: x + 1")
    print(f"Input: {test_input}")
    print(f"RunnableLambda result: {lambda_result}")

    # Lambda with dictionary input
    uppercase_lambda = RunnableLambda(
        lambda data: {"text": data["text"].upper(), "original": data["text"]}
    )
    dict_input = {"text": "hello world"}
    dict_result = uppercase_lambda.invoke(dict_input)

    print(f"\nDictionary lambda function:")
    print(f"Input: {dict_input}")
    print(f"Result: {dict_result}")
    print()

    # Using .pipe() with RunnableLambda to build processing pipelines
    print("Using .pipe() method with RunnableLambda:")

    # Start with a base lambda
    base_processor = RunnableLambda(lambda data: {"text": data["input"], "length": len(data["input"])})

    # Pipe additional processing steps
    add_uppercase = RunnableLambda(lambda data: {**data, "uppercase": data["text"].upper()})
    add_word_count = RunnableLambda(lambda data: {**data, "word_count": len(data["text"].split())})

    # Build pipeline using .pipe()
    processing_pipeline = base_processor.pipe(add_uppercase).pipe(add_word_count)

    pipe_input = {"input": "hello world example"}
    pipe_result = processing_pipeline.invoke(pipe_input)

    print(f"Input: {pipe_input}")
    print(f"After base + .pipe(uppercase) + .pipe(word_count): {pipe_result}")
    print(f"Pipeline built: base → uppercase → word_count")
    print()

elif args.mode == "passthrough":
    # RunnablePassthrough - identity with optional additions
    print(
        "Running passthrough mode: RunnablePassthrough identity with optional additions\n"
    )

    test_input = {"a": 1, "text": "hello"}

    # Simple passthrough - returns input unchanged
    echo = RunnablePassthrough()
    passthrough_result = echo.invoke(test_input)

    print(f"Original input: {test_input}")
    print(f"Simple passthrough result: {passthrough_result}")
    print(f"Input unchanged: {test_input == passthrough_result}")
    print()

    # Using RunnablePassthrough.assign() - pass input through while adding computed fields
    print("Using RunnablePassthrough.assign():")

    # Pass input through and add computed fields
    enhanced_passthrough = RunnablePassthrough.assign(
        text_length=RunnableLambda(lambda data: len(data["text"])),
        text_upper=RunnableLambda(lambda data: data["text"].upper()),
        computed_field=RunnableLambda(lambda data: data["a"] * 10)
    )

    assign_input = {"a": 5, "text": "hello world", "existing": "keep this"}
    assign_passthrough_result = enhanced_passthrough.invoke(assign_input)

    print(f"Input: {assign_input}")
    print(f"After RunnablePassthrough.assign(): {assign_passthrough_result}")
    print(f"Original fields preserved + new fields: text_length, text_upper, computed_field")
    print()

# =============================================================================
# DATA OPERATIONS
# =============================================================================

elif args.mode == "parallel":
    # Parallelism & custom functions
    print("Running parallel mode: parallelism & custom functions\n")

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
    print(f"Parallel processing result: {parallel_result}\n")

    # Dict syntax - convenient way to create RunnableParallel
    print("Using dict syntax for parallel processing:")

    # Create parallel processing using dict syntax
    parallel_dict = {
        "processed": RunnableLambda(lambda x: x["input"].title()),
        "stats": RunnableLambda(lambda x: {"chars": len(x["input"]), "words": len(x["input"].split())}),
        "metadata": RunnableLambda(lambda x: {"timestamp": "2024", "source": "dict_syntax"})
    }

    dict_input = {"input": "hello world from dict syntax"}
    dict_result = RunnableParallel(parallel_dict).invoke(dict_input)

    print(f"Input: {dict_input}")
    print(f"Dict syntax result: {dict_result}")
    print(f"All keys processed in parallel: {list(dict_result.keys())}")
    print()

elif args.mode == "assign":
    # RunnableAssign - adding fields to input dict
    print("Running assign mode: RunnableAssign adding fields to input dict\n")

    assign = RunnableAssign(
        RunnableParallel(length=RunnableLambda(lambda d: len(d["text"])))
    )

    test_input = {"text": "abc"}
    assign_result = assign.invoke(test_input)
    print(f"Original input: {test_input}")
    print(f"After RunnableAssign: {assign_result}")
    print(f"Added field 'length': {assign_result['length']}")
    print()

    # Using .assign() method - convenience method for adding fields
    print("Using .assign() method:")

    # Create a base processing chain
    base_processor = RunnableLambda(lambda data: {"input": data["text"], "processed": data["text"].upper()})

    # Use .assign() to add additional computed fields
    enhanced_processor = base_processor.assign(
        word_count=RunnableLambda(lambda data: len(data["input"].split())),
        char_count=RunnableLambda(lambda data: len(data["input"])),
        metadata=RunnableLambda(lambda data: {"version": "1.0", "method": "assign"})
    )

    assign_input = {"text": "hello world from assign method"}
    assign_method_result = enhanced_processor.invoke(assign_input)

    print(f"Input: {assign_input}")
    print(f"After .assign() with additional fields: {assign_method_result}")
    print(f"Added fields: word_count, char_count, metadata")
    print()

elif args.mode == "pick":
    # RunnablePick - selecting keys from dict
    print("Running pick mode: RunnablePick selecting keys from dict\n")

    test_input = {"text": "a", "length": 1, "x": 0, "unused": "data"}
    pick_result = RunnablePick(["text", "length"]).invoke(test_input)

    print(f"Original input: {test_input}")
    print(f"After RunnablePick ['text', 'length']: {pick_result}")
    print(f"Filtered out keys: {set(test_input.keys()) - set(pick_result.keys())}")
    print()

    # .pick() method - convenience method for creating RunnablePick
    print("Using .pick() method:")

    # Create a chain that generates multiple outputs, then pick specific keys
    multi_output = RunnableParallel(
        text=RunnableLambda(lambda x: x["input"].upper()),
        length=RunnableLambda(lambda x: len(x["input"])),
        reversed=RunnableLambda(lambda x: x["input"][::-1]),
        metadata=RunnableLambda(lambda x: {"source": "test", "timestamp": "2024"})
    )

    # Use .pick() to select only specific keys
    filtered_chain = multi_output.pick(["text", "length"])

    pick_input = {"input": "hello world"}
    pick_method_result = filtered_chain.invoke(pick_input)

    print(f"Input: {pick_input}")
    print(f"After .pick(['text', 'length']): {pick_method_result}")
    print(f"Keys filtered out: reversed, metadata")
    print()

elif args.mode == "each":
    # RunnableEach - mapping over list inputs
    print("Running each mode: RunnableEach mapping over list inputs\n")

    # Apply uppercase function to each item in list
    upper_each = RunnableEach(bound=RunnableLambda(lambda s: s.upper()))
    test_list = ["hello", "world", "test"]
    each_result = upper_each.invoke(test_list)

    print(f"RunnableEach with uppercase function:")
    print(f"Input list: {test_list}")
    print(f"Result after RunnableEach: {each_result}")

    # Apply length function to each item in list
    length_each = RunnableEach(bound=RunnableLambda(lambda s: len(s)))
    length_result = length_each.invoke(test_list)

    print(f"\nRunnableEach with length function:")
    print(f"Input list: {test_list}")
    print(f"Result after RunnableEach: {length_result}")
    print()

    # Using .map() method - convenience method for creating RunnableEach
    print("Using .map() method:")

    # Create a processing chain and use .map() to apply it to each item
    text_processor = RunnableLambda(lambda s: {"original": s, "processed": s.upper(), "length": len(s)})

    # Use .map() to apply the processor to each item in the list
    mapped_chain = text_processor.map()

    map_input = ["hello", "world", "example"]
    map_result = mapped_chain.invoke(map_input)

    print(f"Input list: {map_input}")
    print(f"After .map() with text processor: {map_result}")
    print(f"Each item transformed into dict with original, processed, length")
    print()

# =============================================================================
# CONTROL FLOW
# =============================================================================

elif args.mode == "branch":
    # RunnableBranch - conditional flow selection
    print("Running branch mode: RunnableBranch conditional flow\n")

    branch = RunnableBranch(
        (lambda s: len(s) > 10, RunnableLambda(lambda s: "LONG")),
        (lambda s: s.isupper(), RunnableLambda(lambda s: "UPPER")),
        RunnableLambda(lambda s: "DEFAULT"),  # default fallback
    )

    test_inputs = ["HELLO", "hello world there", "hello"]
    for test_input in test_inputs:
        result = branch.invoke(test_input)
        print(f"Input: '{test_input}' -> Branch result: {result}")
    print()

elif args.mode == "retry":
    # RunnableRetry - automatic retry with .with_retry
    print("Running retry mode: RunnableRetry automatic retry with .with_retry\n")

    attempts = {"n": 0}

    def flaky(_):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ValueError(f"transient fail #{attempts['n']}")
        return f"ok after {attempts['n']}"

    base = RunnableLambda(flaky)

    # A) Using .with_retry() method (convenient approach)
    robust1 = base.with_retry(
        retry_if_exception_type=(ValueError,),  # retry only when ValueError
        stop_after_attempt=5,  # max 5 attempts (default 3)
        wait_exponential_jitter=True,  # backoff with jitter
    )

    print("Method A: Using .with_retry()")
    print(f"Attempts counter before: {attempts['n']}")
    result1 = robust1.invoke(None)
    print(f"Result: {result1}")
    print(f"Total attempts made: {attempts['n']}")
    print()

    # Reset counter for second example
    attempts["n"] = 0

    # B) Using RunnableRetry class directly (explicit approach)
    robust2 = RunnableRetry(
        bound=base,
        retry_exception_types=(ValueError,),
        max_attempt_number=5,
        wait_exponential_jitter=True,
    )

    print("Method B: Using RunnableRetry class")
    print(f"Attempts counter before: {attempts['n']}")
    result2 = robust2.invoke(None)
    print(f"Result: {result2}")
    print(f"Total attempts made: {attempts['n']}")
    print()

elif args.mode == "fallbacks":
    # RunnableWithFallbacks - plan B with .with_fallbacks
    print("Running fallbacks mode: RunnableWithFallbacks plan B with .with_fallbacks\n")

    # Primary runnable: always throws error (simulates LLM/API failure)
    primary = RunnableLambda(
        lambda _: (_ for _ in ()).throw(RuntimeError("Primary service failed"))
    )
    # Fallback runnable: returns constant response
    fallback = RunnableLambda(lambda _: "OK from fallback service")

    # Method A: Using .with_fallbacks() method
    safe = primary.with_fallbacks(
        [fallback],
        exceptions_to_handle=(
            RuntimeError,
        ),  # only switch to fallback on these exceptions
    )

    print("Method A: Using .with_fallbacks()")
    print("Testing primary runnable that always fails...")
    result1 = safe.invoke(None)
    print(f"Result: {result1}")
    print("✓ Fallback was triggered successfully")
    print()

    # Method B: Using RunnableWithFallbacks class directly
    safe2 = RunnableWithFallbacks(
        runnable=primary,
        fallbacks=[fallback],
        exceptions_to_handle=(RuntimeError,),
    )

    print("Method B: Using RunnableWithFallbacks class")
    print("Testing same scenario with explicit class...")
    result2 = safe2.invoke(None)
    print(f"Result: {result2}")
    print("✓ Fallback was triggered successfully")
    print()

    # Example with exception passing to fallback
    def will_fail(input_dict):
        raise ValueError("rate limit exceeded")

    # Fallback receives dict with exception under "err" key
    def explain(input_dict):
        return (
            f"fallback due to: {type(input_dict['err']).__name__} - {input_dict['err']}"
        )

    primary_with_error = RunnableLambda(will_fail)
    fallback_with_error = RunnableLambda(explain)

    safe3 = primary_with_error.with_fallbacks(
        [fallback_with_error],
        exceptions_to_handle=(ValueError,),
        exception_key="err",  # exception will be passed to fallback under "err" key
    )

    print("Method C: Fallback with exception information")
    print("Testing fallback that receives exception details...")
    result3 = safe3.invoke({})
    print(f"Result: {result3}")
    print("✓ Exception information passed to fallback successfully")
    print()

# =============================================================================
# ADVANCED FEATURES
# =============================================================================

elif args.mode == "history":
    # RunnableWithMessageHistory - managing chat history
    print("Running history mode: RunnableWithMessageHistory managing chat history\n")

    # In-memory storage for demo
    store = {}

    def get_session_history(session_id: str) -> ChatMessageHistory:
        if session_id not in store:
            store[session_id] = ChatMessageHistory()
        return store[session_id]

    # Create a conversational chain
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

    # Wrap with message history
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    # Test conversation with context tracking
    config = {"configurable": {"session_id": "user123"}}

    print("Testing conversational chain with message history:")
    print("=" * 50)

    # First interaction - introducing Alice
    print("Turn 1:")
    print("User: Hi, I'm Alice")
    response1 = chain_with_history.invoke({"input": "Hi, I'm Alice"}, config=config)
    print(f"Assistant: {response1}")
    print()

    # Second interaction - testing if assistant remembers the name
    print("Turn 2:")
    print("User: What's my name?")
    response2 = chain_with_history.invoke({"input": "What's my name?"}, config=config)
    print(f"Assistant: {response2}")
    print()

    # Third interaction - testing conversation flow
    print("Turn 3:")
    print("User: Tell me a joke about my name")
    response3 = chain_with_history.invoke(
        {"input": "Tell me a joke about my name"}, config=config
    )
    print(f"Assistant: {response3}")
    print()

    # Show session history
    session_history = get_session_history("user123")
    print(
        f"✓ Conversation history maintained: {len(session_history.messages)} messages stored"
    )
    print("✓ Context successfully tracked across multiple turns")
    print()

elif args.mode == "configurable":
    # RunnableConfigurableFields - runtime parameters with .configurable_fields
    print(
        "Running configurable mode: RunnableConfigurableFields runtime parameters with .configurable_fields\n"
    )

    # Method A: Make fields configurable at runtime using .configurable_fields()
    llm_cfg = model.configurable_fields(
        temperature=ConfigurableField(id="llm_temp", name="LLM Temperature"),
        model=ConfigurableField(id="llm_model", name="Model Name"),
    )

    prompt_simple = ChatPromptTemplate.from_template("One-word answer to: {q}")
    chain_cfg = prompt_simple | llm_cfg | StrOutputParser()

    print("Method A: Using .configurable_fields()")
    print("Testing temperature and model changes at runtime...")

    # 1) Change temperature and model at invocation time
    print("\nTest 1: High temperature (1.0) + Haiku model")
    result1 = chain_cfg.invoke(
        {"q": "hello"},
        config={
            "configurable": {"llm_temp": 1.0, "llm_model": "claude-3-5-haiku-latest"}
        },
    )
    print(f"Result: {result1}")

    # 2) Different settings (no model specified → uses base object default)
    print("\nTest 2: Low temperature (0.0) + default model")
    result2 = chain_cfg.invoke(
        {"q": "hello"}, config={"configurable": {"llm_temp": 0.0}}
    )
    print(f"Result: {result2}")

    print("\n" + "=" * 50)

    # Method B: Explicit wrapper with configurable field map
    print("Method B: Using RunnableConfigurableFields class")
    llm_direct = RunnableConfigurableFields(
        default=model,
        fields={
            "temperature": ConfigurableField(id="temp", name="LLM Temperature"),
            "model": ConfigurableField(id="model_name", name="Model Name"),
        },
    )

    chain_direct = prompt_simple | llm_direct | StrOutputParser()

    # Pass values through config
    print("\nTest 3: Medium temperature (0.7) + Haiku model via explicit wrapper")
    result3 = chain_direct.invoke(
        {"q": "hello"},
        config={"configurable": {"temp": 0.7, "model_name": "claude-3-5-haiku-latest"}},
    )
    print(f"Result: {result3}")

    print("\n✓ Runtime parameter configuration working successfully")
    print("✓ Both .configurable_fields() and RunnableConfigurableFields demonstrated")
    print()

elif args.mode == "langgraph":
    # LangGraph minimal version (compiles to Runnable)
    print("Running LangGraph mode: minimal version that compiles to Runnable\n")

    class AgentState(TypedDict):
        question: str
        messages: Annotated[list[AnyMessage], add_messages]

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
    app = g.compile(checkpointer=memory)  # <- Runnable

    cfg = {"configurable": {"thread_id": "demo-1"}}

    langgraph_result = app.invoke(
        {
            "question": "What is a Runnable in LangChain/LangGraph?",
            "messages": [HumanMessage("What is a Runnable in LangChain/LangGraph?")],
        },
        config=cfg,
    )

    print("LangGraph result:")
    print(f"  Question: {langgraph_result['question']}")
    print("  Messages:")
    for i, msg in enumerate(langgraph_result["messages"]):
        msg_type = type(msg).__name__
        content = msg.content if hasattr(msg, "content") else str(msg)
        print(f"    {i+1}. {msg_type}: {content}")
    print()

