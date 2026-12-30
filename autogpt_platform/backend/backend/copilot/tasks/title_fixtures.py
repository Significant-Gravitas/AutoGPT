"""The title model's answers, for the tests of a new task's short title."""

from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage


def title_response(content: str | None) -> ChatCompletion:
    """The title model's completed answer, with *content* as its words."""
    message = ChatCompletionMessage(role="assistant", content=content)
    return ChatCompletion(
        id="cmpl-title",
        choices=[Choice(index=0, message=message, finish_reason="stop")],
        created=0,
        model="title-model",
        object="chat.completion",
    )


def title_answer(content: str | None) -> tuple[str, ChatCompletion]:
    """What ``_generate_session_title`` returns for a call that answered."""
    return content or "", title_response(content)
