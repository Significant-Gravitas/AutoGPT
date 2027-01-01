"""Which CallRail account a block works in.

https://apidocs.callrail.com/#listing-all-accounts
"""

import re

from pydantic import Field

from backend.sdk import BlockSchemaInput, CredentialsMetaInput, SchemaField

from ._api import CallRailAPI
from ._config import callrail_credentials_field
from ._records import Record

_MAX_NAMED = 10


class AccountInput(BlockSchemaInput):
    credentials: CredentialsMetaInput = callrail_credentials_field()
    account: str = SchemaField(
        default="",
        description=(
            "Name or ID of the CallRail account. Only needed when the API key "
            "reaches several; the ID saves a request on every run"
        ),
        advanced=True,
    )


class _Account(Record):
    # It becomes part of every path.
    id: str = Field(pattern="^[A-Za-z0-9]+$")
    name: str = ""

    def __str__(self) -> str:
        return f"{self.name} ({self.id})"


class _Accounts(Record):
    accounts: list[_Account]
    total_records: int = Field(ge=0)


async def account_path(api: CallRailAPI, account: str) -> str:
    """The start of every path in the account named, or in the only one."""
    wanted = account.strip()
    # The ID CallRail returns, or the nine digits in its web address.
    if re.fullmatch(r"ACC[0-9a-f]{32}|[0-9]{9}", wanted):
        return f"/a/{wanted}"
    reply = await api.get(_Accounts, "/a.json", [("per_page", "250")])
    matches = [
        one
        for one in reply.accounts
        if not wanted or one.name.strip().casefold() == wanted.casefold()
    ]
    listed_all = reply.total_records <= len(reply.accounts)
    if len(matches) == 1 and listed_all:
        return f"/a/{matches[0].id}"
    if not reply.accounts:
        raise ValueError("This API key does not reach any CallRail account.")
    problem = (
        "This API key reaches several CallRail accounts."
        if not wanted
        else (
            "This API key reaches too many CallRail accounts to pick one by name."
            if not listed_all
            else (
                f"Several CallRail accounts are named {wanted!r}."
                if matches
                else f"This API key reaches no CallRail account named {wanted!r}."
            )
        )
    )
    named = (
        _named(matches, len(matches))
        if wanted and matches
        else _named(reply.accounts, reply.total_records)
    )
    raise ValueError(f"{problem} Set account to one of these IDs: {named}.")


def _named(accounts: list[_Account], total: int) -> str:
    shown = accounts[:_MAX_NAMED]
    listed = ", ".join(map(str, shown))
    left_out = max(total, len(accounts)) - len(shown)
    return f"{listed} and {left_out} more" if left_out > 0 else listed
