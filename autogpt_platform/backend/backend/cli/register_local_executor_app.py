"""Register the Local PC executor's OAuth app in this deployment's database.

    poetry run register-local-executor-app

A fresh self-hosted install has no account yet and no app for
`autogpt-shim auth` to sign in through, so pairing a computer fails until an
admin registers one. The installer runs this once the backend is up. The app
is written without an owner and is idempotent: a deployment that already holds
the app is left as it is.

Exit status: 0 when the app is registered and can sign a computer in, 1 when
it is registered but something in it stops that (the problems are printed).
"""

import argparse
import asyncio
import logging
import sys

from backend.api.features.local_executor.oauth_app import (
    check_local_executor_oauth_app,
    ensure_local_executor_oauth_app,
)
from backend.data import db as database

_DESCRIPTION = "Register the Local PC executor's OAuth app in this deployment."


def main() -> None:
    argparse.ArgumentParser(description=_DESCRIPTION).parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    sys.exit(asyncio.run(_run()))


async def _run() -> int:
    await database.connect()
    try:
        outcome = await ensure_local_executor_oauth_app(None)
        check = await check_local_executor_oauth_app()
    finally:
        await database.disconnect()
    if outcome == "created":
        print(f"Registered the Local PC app ({check.client_id}).")
    else:
        print(f"The Local PC app ({check.client_id}) is already registered.")
    for note in check.notes:
        print(f"note: {note}")
    if check.problems:
        print(
            "error: a computer cannot sign in through it yet: "
            + "; ".join(check.problems),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    main()
