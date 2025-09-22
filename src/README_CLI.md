# LCEL Interactive Learning CLI

An interactive command-line interface for learning LangChain Expression Language (LCEL) concepts in the optimal order.

## Quick Start

```bash
# Run the interactive CLI
python src/runnable_cli.py

# Or run individual modes directly
python src/runnable.py --mode basic
```

## Features

### 🎯 **Guided Learning Experience**
- **Learning Progression**: Modes are ordered from basic to advanced concepts
- **Smart Suggestions**: CLI suggests the next logical mode based on your progress
- **Progress Tracking**: Keep track of completed modes and learning progress

### 📚 **Learning Path**

#### Foundation (Essential LCEL)
1. **basic** - Core LCEL: prompt → model → parser (invoke, batch, stream)
2. **sequence** - Step composition with RunnableSequence and .pipe()
3. **lambda** - Custom functions with RunnableLambda
4. **passthrough** - Identity operations with RunnablePassthrough.assign()

#### Data Operations
5. **parallel** - Concurrent execution with RunnableParallel and dict syntax
6. **assign** - Adding computed fields with .assign()
7. **pick** - Selecting specific fields with .pick()
8. **each** - List processing with RunnableEach and .map()

#### Control Flow
9. **branch** - Conditional execution with RunnableBranch
10. **retry** - Error recovery with .with_retry()
11. **fallbacks** - Alternative execution paths with .with_fallbacks()

#### Advanced Features
12. **history** - Stateful conversations with RunnableWithMessageHistory
13. **configurable** - Runtime parameters with .configurable_fields()
14. **langgraph** - Complex graph-based workflows with LangGraph

## Interactive Commands

- **Enter** - Accept suggested mode
- **[mode_name]** - Run specific mode (e.g., `basic`, `sequence`)
- **help** - Show detailed mode descriptions
- **status** - View learning progress
- **quit** - Exit the CLI

## Example Session

```
🚀 LangChain LCEL Interactive Learning Experience

💡 Suggested next mode: 'basic'
   Core LCEL: prompt → model → parser (invoke, batch, stream)

Select mode (or press Enter for 'basic'): [Enter]

🏃 Running mode: basic
📋 Core LCEL: prompt → model → parser (invoke, batch, stream)
===============================================================================
Running basic mode: prompt → model → parser

Single invoke result: Runnable simplifies the API...
✅ Mode 'basic' completed successfully!

💡 Suggested next mode: 'sequence'
   Step composition with RunnableSequence and .pipe()

Select mode (or press Enter for 'sequence'):
```

## Benefits

1. **Structured Learning**: Follow the optimal learning progression
2. **Comprehensive Coverage**: Both explicit classes and convenience methods
3. **Interactive Experience**: Learn at your own pace with guided suggestions
4. **Progress Tracking**: See what you've completed and what's next
5. **Flexibility**: Jump to any mode or follow suggestions

## Requirements

- Python 3.8+
- LangChain dependencies (see `requirements.txt`)
- Environment variables configured (`.env` file)

You can use either Anthropic or OpenAI as the LLM backend. Precedence is Anthropic if both are set.

Set your keys in `.env` (or your shell):

```bash
# Anthropic (preferred if present)
ANTHROPIC_API_KEY=your_key

# OpenAI (used if Anthropic not set)
OPENAI_API_KEY=your_key
```

For offline/test runs you can bypass real API calls by setting:

```bash
LCEL_TEST_MODE=1
```
This uses a lightweight fake model that returns deterministic responses while preserving the same outputs/prints structure.

Start your LCEL learning journey today! 🚀