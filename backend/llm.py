"""LLM client for an OpenAI-compatible API.

Maintains per-connection history (trimmed to the last N turns) and streams the
response sentence-by-sentence so the caller can start TTS on the first sentence.
"""
import re

from openai import OpenAI

import config

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.OPENAI_API_KEY or "sk-no-key",
            base_url=config.OPENAI_BASE_URL,
        )
    return _client


def _build_messages(transcript, history, system_prompt):
    msgs = [{"role": "system", "content": system_prompt or config.SYSTEM_PROMPT}]
    # history is a flat list of {"role","content"}; keep last N turns (2 msgs/turn)
    trimmed = history[-(config.MAX_HISTORY_TURNS * 2):]
    msgs.extend(trimmed)
    msgs.append({"role": "user", "content": transcript})
    return msgs


_SENT_END = re.compile(r"(.+?[.!?])(\s+|$)", re.S)


def stream_sentences(transcript, history, system_prompt=None, model=None):
    """Yield response text sentence-by-sentence as it streams from the API.

    The final accumulated text is available by joining yielded chunks.
    """
    client = _get_client()
    model = model or config.OPENAI_MODEL
    messages = _build_messages(transcript, history, system_prompt)

    stream = client.chat.completions.create(
        model=model, messages=messages, stream=True, temperature=0.7,
    )
    buffer = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        buffer += delta
        # emit complete sentences as they form
        while True:
            m = _SENT_END.match(buffer)
            if not m:
                break
            sentence = m.group(1).strip()
            buffer = buffer[m.end():]
            if sentence:
                yield sentence
    if buffer.strip():
        yield buffer.strip()


def chat(transcript, history, system_prompt=None, model=None) -> str:
    """Non-streaming convenience wrapper. Returns the full response text."""
    return " ".join(stream_sentences(transcript, history, system_prompt, model))
