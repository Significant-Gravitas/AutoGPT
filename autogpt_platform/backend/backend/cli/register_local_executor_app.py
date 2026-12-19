"""Register the Local PC executor's OAuth app in this deployment's database.

    poetry run register-local-executor-app

A fresh self-hosted install has no account yet and no app for
`autogpt-shim auth` to sign in through, so pairing a computer fails until an
admin registers one. The installer runs this once the backend is up. The app
is written without an owner and is idempotent: a deployment that already holds
the app is left as it is.

A client ID that is a metadata document's address (an https URL with a path,
see `is_metadata_document_client_id`) belongs to that document, and the OAuth
routes take an app with no owner under it for the client the document
describes: it can never sign a computer in, and the document's host can
rewrite it. So under such an ID this registers nothing and fails, unless an
admin has registered the app there, which gives it an owner.

Exit status: 0 when the app is registered and can sign a computer in, 1 when
it can't (the reason is printed).
"""

import argparse
import asyncio
import logging
import sys

from backend.api.features.local_executor.oauth_app import (
    check_local_executor_oauth_app,
    ensure_local_executor_oauth_app,
)
from backend.api.features.oauth_client_metadata import is_metadata_document_client_id
from backend.copilot.config import ChatConfig
from backend.data import db as database
from backend.data.auth.oauth import get_oauth_application

_DESCRIPTION = "Register the Local PC executor's OAuth app in this deployment."
_WEB_ADDRESS_CLIENT_ID = (
    "error: CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID is a web address, which this "
    "server reads as the address of an app's metadata document. An app under it "
    "with no owner can never sign a computer in, and this command registers the "
    "app without one. Set it to an ID that is not a web address, or unset it for "
    "the default; or register the app as an admin, which gives it an owner. If "
    "an app with no owner already holds the ID, delete it in the admin area "
    "first: that revokes its codes and tokens, so every computer signed in "
    "through it signs in again."
)


def main() -> None:
    argparse.ArgumentParser(description=_DESCRIPTION).parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    sys.exit(asyncio.run(_run()))


async def _run() -> int:
    client_id = ChatConfig().local_pc_executor_oauth_client_id
    await database.connect()
    try:
        if is_metadata_document_client_id(client_id):
            app = await get_oauth_application(client_id)
            if app is None or app.owner_id is None:
                print(_WEB_ADDRESS_CLIENT_ID, file=sys.stderr)
                return 1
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
