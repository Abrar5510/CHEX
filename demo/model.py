"""Asks the CHEX model, and checks each quote it gives against the document."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from enum import Enum

from pydantic import BaseModel, ValidationError

from prompts import BANK_SYSTEM_PROMPT, STRICT_SUFFIX, SYSTEM_PROMPT

SERVER = os.environ.get("MLX_SERVER_URL", "").rstrip("/")
MAX_CHARS = 32_000  # About 8,000 tokens.
TIMEOUT_SECONDS = 120


class Label(str, Enum):
    GROUNDED = "GROUNDED"
    ABSENT = "ABSENT"
    CONTRADICTS_PRIOR = "CONTRADICTS_PRIOR"


class Answer(BaseModel):
    label: Label
    answer: str | None = None
    citation: str | None = None
    reasoning: str = ""


class Summary(BaseModel):
    total_credits: str | None = None
    total_debits: str | None = None
    largest_transaction: str | None = None
    recurring_payments: list[str] | None = None
    flags: list[str] | None = None
    raw_reasoning: str = ""


class ModelError(Exception):
    """The model gave no usable answer. The message is shown to the person."""


def _send(messages: list[dict]) -> str:
    if not SERVER:
        raise ModelError("No model is connected. Start the demo with MLX_SERVER_URL set to your model server.")
    request = urllib.request.Request(
        f"{SERVER}/v1/chat/completions",
        data=json.dumps({"messages": messages, "max_tokens": 512, "temperature": 0.0}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.load(response)["choices"][0]["message"]["content"]
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        print(f"Model server: {error!r}")
        raise ModelError("The model server did not answer. Check that it is running, then ask again.") from error


def _objects(text: str):
    """Every JSON object in the reply. The model may write around it."""
    decoder = json.JSONDecoder()
    for start in (match.start() for match in re.finditer(r"\{", text or "")):
        try:
            yield decoder.raw_decode(text, start)[0]
        except ValueError:
            continue


def _request(system: str, tag: str, document: str, question: str, shape: type[BaseModel]):
    prompt = f"[{tag}]\n{document[:MAX_CHARS]}\n[/{tag}]\n\nQuestion: {question}"
    for suffix in ("", STRICT_SUFFIX):
        reply = _send([{"role": "system", "content": system}, {"role": "user", "content": prompt + suffix}])
        for found in _objects(reply):
            # Every field of a summary is optional, so any object would fit it.
            if not shape.model_fields.keys() & found.keys():
                continue
            try:
                return shape.model_validate(found)
            except ValidationError as error:
                print(f"Unusable reply: {error.error_count()} problems")
    # Not the same as ABSENT: nothing was learned about the document.
    raise ModelError("The model's reply could not be read, so there is no answer. Try asking in other words.")


def ask_contract(contract: str, question: str) -> Answer:
    return _request(SYSTEM_PROMPT, "CONTRACT", contract, question, Answer)


def ask_statement(statement: str, question: str) -> Answer:
    return _request(BANK_SYSTEM_PROMPT, "STATEMENT", statement, question, Answer)


def summarise(statement: str) -> Summary:
    return _request(BANK_SYSTEM_PROMPT, "STATEMENT", statement, "SUMMARISE", Summary)


_ALIKE = {**dict.fromkeys("'‘’", "['‘’]"), **dict.fromkeys('"“”', '["“”]'), **dict.fromkeys("-‐‑–—", "[-‐‑–—]")}


def find_quote(document: str, quote: str | None) -> list[tuple[int, int]]:
    """Where the quote stands in the document, or an empty list if any part of it is not there.

    Spacing, capitals and the style of quote marks and dashes may differ. "..." skips over text.
    """
    spans: list[tuple[int, int]] = []
    for part in filter(str.strip, re.split(r"\.{3}|…", quote or "")):
        words = ("".join(_ALIKE.get(char, re.escape(char)) for char in word) for word in part.split())
        match = re.compile(r"\s+".join(words), re.IGNORECASE).search(document, spans[-1][1] if spans else 0)
        if not match:
            return []
        spans.append(match.span())
    return spans
