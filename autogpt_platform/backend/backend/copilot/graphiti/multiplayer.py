"""Memory in a multiplayer chat.

Everyone in a multiplayer chat reads what Otto writes there, and the chat holds
every person's words. So no one's personal memory is read into it or written
from it: the turn's memory is off, and the memory tools say so when called.
"""

MULTIPLAYER_MEMORY_OFF = (
    "Memory is off in a chat with other people in it, so nothing personal is "
    "shared with them. Answer from this chat alone."
)
