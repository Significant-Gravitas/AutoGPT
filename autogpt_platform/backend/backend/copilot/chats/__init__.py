"""The chat service: start a chat with Otto or an expert, and send it messages.

Every caller goes through these operations, so a message is admitted, and its
turn started, queued or steered, the same way whoever sends it. The web chat's
routes in ``backend.api.features.chat.routes`` are the HTTP side over them.
"""
