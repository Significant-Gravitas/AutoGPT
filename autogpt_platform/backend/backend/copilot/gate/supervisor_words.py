"""How a card words the supervisor's reason for asking, on Home's attention
rows and a linked channel's card; the chat's card says the same through the
frontend's ``reasonLine``.

A doubt about scope (the call goes beyond what was asked) is the Expert's own
question, so it reads with no frame. A doubt about risk keeps "Not sure this
is safe." before one plain sentence. The LLM alone (no Jev key, or Jev timed
out or failed) names no doubt, and its reason is written for engineers on the
measured rubric, so the card asks in a plain sentence of its own; the stored
reason stays for analysis. A reason no model wrote (a call too long to judge)
or on a row from before reads as it always did.
"""

_SAFE = "Not sure this is safe"
_GO_AHEAD = "Want me to go ahead?"
_CHECK_FIRST = "I want to check this with you before I go ahead."


def supervisor_line(
    reason: str, doubt: str | None, decided_by: str | None = None
) -> str:
    if doubt == "scope":
        sentence = _sentence(reason)
        return sentence if sentence.endswith("?") else f"{sentence} {_GO_AHEAD}"
    if doubt == "risk":
        return f"{_SAFE}. {_sentence(reason)}"
    if decided_by == "llm":
        return _CHECK_FIRST
    return f"{_SAFE}: {reason}"


def _sentence(text: str) -> str:
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."
