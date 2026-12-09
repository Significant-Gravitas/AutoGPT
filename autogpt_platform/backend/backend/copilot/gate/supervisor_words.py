"""How a card words the supervisor's reason for asking, on Home's attention
rows and a linked channel's card; the chat's card says the same through the
frontend's ``reasonLine``.

A doubt about scope (the call goes beyond what was asked) is the Expert's own
question, so it reads with no frame. A doubt about risk keeps "Not sure this
is safe." before one plain sentence. A reason with no doubt, written by the
LLM alone or on a row from before, reads as it always did.
"""

_SAFE = "Not sure this is safe"
_GO_AHEAD = "Want me to go ahead?"


def supervisor_line(reason: str, doubt: str | None) -> str:
    if doubt == "scope":
        sentence = _sentence(reason)
        return sentence if sentence.endswith("?") else f"{sentence} {_GO_AHEAD}"
    if doubt == "risk":
        return f"{_SAFE}. {_sentence(reason)}"
    return f"{_SAFE}: {reason}"


def _sentence(text: str) -> str:
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."
