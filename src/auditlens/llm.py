"""The one place that creates the chat model, so every caller gets the same settings.

The timeout covers each HTTP request to Ollama (threat 6 in docs/guardrails.md): a hung
model call raises httpx.TimeoutException instead of blocking the run forever. Inside a
tool the error is recorded in tool_errors (the gate sends the run to a person); in the
agent or finalize step it ends the run, and investigate() saves it with status "error".
"""

from langchain_ollama import ChatOllama

from auditlens.config import settings


def make_chat(
    timeout_s: float = settings.llm_timeout_s, base_url: str = settings.ollama_base_url
) -> ChatOllama:
    return ChatOllama(
        model=settings.ollama_model,
        base_url=base_url,
        temperature=0,
        client_kwargs={"timeout": timeout_s},
    )
