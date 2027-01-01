"""The chat service: start a chat with Otto or an expert, and send it messages.

The web chat's ``POST /sessions`` and ``POST /sessions/{id}/stream`` routes in
``backend.api.features.chat.routes`` go through these operations, so a message
they send is admitted, and its turn started, queued or steered, the same way
for any caller that uses them. Not every path does yet: the pending-message
route (``queue_pending_message``) and ``backend.copilot.continuation`` still
admit and schedule turns themselves.
"""
