"""``python -m scripted_model``: serve scripts from SCRIPTED_MODEL_SCRIPTS_DIR.

It listens on SCRIPTED_MODEL_HOST: every address unless set, as a container
needs, and 127.0.0.1 when the backend's tests start it on their own machine.

With SCRIPTED_MODEL_TLS_PORT set, the same fakes are served over TLS on that
port too, with a certificate for the names in SCRIPTED_MODEL_TLS_NAMES (comma
separated) whose authority goes to SCRIPTED_MODEL_TLS_CA_DIR (see tls.py).
"""

import logging
import os
import threading
from pathlib import Path

from .server import ScriptedModelServer, logger
from .tls import make_certificates


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("SCRIPTED_MODEL_LOG_LEVEL", "INFO"),
        format="%(asctime)s scripted-model %(levelname)s %(message)s",
    )
    host = os.environ.get("SCRIPTED_MODEL_HOST", "0.0.0.0")
    port = int(os.environ.get("SCRIPTED_MODEL_PORT", "4010"))
    scripts_dir = Path(os.environ.get("SCRIPTED_MODEL_SCRIPTS_DIR", "/scripts"))
    server = ScriptedModelServer((host, port), scripts_dir)
    if tls_port := os.environ.get("SCRIPTED_MODEL_TLS_PORT"):
        serve_tls(server, int(tls_port))
    known = sorted(p.stem for p in scripts_dir.glob("*.json"))
    # The address and port it is bound to, the port differing from the one
    # asked for when that was 0: the backend's tests start it that way and
    # read them here.
    logger.info(
        "serving on %s:%s with scripts from %s: %s",
        *server.server_address[:2],
        scripts_dir,
        known,
    )
    server.serve_forever()


def serve_tls(server: ScriptedModelServer, port: int) -> None:
    """The fakes over TLS on ``port``, ready before the plain port answers,
    so a stack that waits for the plain port's health check finds both."""
    names = [
        name.strip()
        for name in os.environ.get("SCRIPTED_MODEL_TLS_NAMES", "localhost").split(",")
        if name.strip()
    ]
    ca_dir = Path(os.environ.get("SCRIPTED_MODEL_TLS_CA_DIR", "/tls"))
    secure = server.secure_twin(port, make_certificates(ca_dir, names))
    threading.Thread(target=secure.serve_forever, name="tls", daemon=True).start()
    logger.info(
        "serving TLS on %s:%s for %s; its authority is in %s",
        *secure.server_address[:2],
        ", ".join(names),
        ca_dir,
    )


if __name__ == "__main__":
    main()
