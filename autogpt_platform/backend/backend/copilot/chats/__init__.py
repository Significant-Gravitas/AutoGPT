"""The chat service: start a chat with Otto or an expert, and send it messages.

The web chat's ``POST /sessions`` and ``POST /sessions/{id}/stream`` routes in
``backend.api.features.chat.routes`` go through these operations, and so does
an outside app, an AI client the person connected to AutoGPT's MCP server or
API (``outside.py`` says what differs for one). A message is admitted, and
its turn started, queued or steered, the same way whichever of them sends it,
and a refusal is a typed one (``refusals.py``). The pending-message route
(``queue_pending_message``) and ``backend.copilot.continuation`` schedule
their own turns, admitted by the same checks (``admission.py``, ``plan.py``).
"""
