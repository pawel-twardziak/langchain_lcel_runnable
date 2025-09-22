#!/usr/bin/env python3
"""
Chainlit GUI for LCEL examples with per-turn mode selection, source view, and streamed output.

Usage:
  chainlit run src/chainlit_app.py -w
"""

import asyncio
from typing import Optional

import chainlit as cl
from chainlit import Action, AskActionMessage

from runnable_api import (MODES, get_backend_in_use, get_mode_source,
                          get_next_suggested_mode, run_mode, set_api_keys)

WELCOME = (
    "Welcome to LCEL Lab! Pick a mode each turn. I'll show its source and the output.\n"
    "Next mode will be suggested (marked with ⭐) based on the learning order.\n"
    "Modes you've already run are marked with 🟢."
)


@cl.on_chat_start
async def on_start():
    cl.user_session.set("last_mode", None)
    cl.user_session.set("visited_modes", set())
    backend = get_backend_in_use()
    await cl.Message(content=f"{WELCOME}\nCurrent backend: {backend}").send()

    # Drive the interaction as a guided loop
    suggested: Optional[str] = MODES[0]
    while True:
        selected = await _ask_for_mode(suggested)
        if not selected:
            break
        await _run_mode(selected)
        suggested = get_next_suggested_mode(selected) or MODES[0]


async def _ask_for_mode(suggested: Optional[str] = None) -> Optional[str]:
    # Render actions as chips; suggested mode appears first and is visually marked
    visited = cl.user_session.get("visited_modes") or set()
    ordered = (
        [suggested] + [m for m in MODES if m != suggested]
        if suggested in MODES
        else MODES
    )
    actions = []
    for m in ordered:
        label = f"⭐ {m}" if suggested in MODES and m == suggested else m
        if m in visited:
            label = f"{label} 🟢"
        actions.append(Action(name="select_mode", payload={"mode": m}, label=label))
    res = await AskActionMessage(
        content="Select an LCEL mode to run:",
        actions=actions,
        timeout=3600,
    ).send()
    # Res may be an Action or dict depending on version
    if res is None:
        return None
    payload = getattr(res, "payload", None)
    if payload is None and isinstance(res, dict):
        payload = res.get("payload")
    mode = None
    if isinstance(payload, dict):
        mode = payload.get("mode")
    return mode if mode in MODES else None


@cl.on_settings_update
async def on_settings_update(settings: dict):
    # Allow setting API keys from the settings panel
    openai = settings.get("OPENAI_API_KEY")
    anthropic = settings.get("ANTHROPIC_API_KEY")
    if openai or anthropic:
        set_api_keys(openai_key=openai, anthropic_key=anthropic)
        await cl.Message(content=f"Backend reloaded: {get_backend_in_use()}").send()


# Free-form messages aren't used in this guided flow
@cl.on_message
async def on_message(message: cl.Message):
    await cl.Message(content="Use the selector prompt to choose a mode.").send()


# Removed explicit select_change event handling; we rely on AskUserMessage


async def _run_mode(mode: str):
    cl.user_session.set("last_mode", mode)
    # Track visited modes for visual marking in the selector
    visited = cl.user_session.get("visited_modes") or set()
    visited.add(mode)
    cl.user_session.set("visited_modes", visited)

    # Show source
    try:
        src = get_mode_source(mode)
        await cl.Message(content=f"```python\n{src}\n```").send()
    except Exception as e:
        await cl.Message(content=f"Failed to load source: {e}").send()

    # Stream output
    msg = cl.Message(content="")
    await msg.send()

    def _emit(chunk: str) -> None:
        msg.content += chunk if chunk.endswith("\n") else chunk

    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(None, lambda: run_mode(mode, emit=_emit))
    except Exception as e:
        msg.content += f"\nError: {e}\n"
    finally:
        await msg.update()

    # Ask for the next mode will be handled by the driver loop
