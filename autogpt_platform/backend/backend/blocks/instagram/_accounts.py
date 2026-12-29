"""The Instagram accounts one connection covers.

A sign-in is for a business portfolio, and its owner picks which of the portfolio's
Instagram accounts to share, so one token can cover several.
"""

from pydantic import BaseModel, Field, TypeAdapter

from backend.sdk import OAuth2Credentials

from ._errors import InstagramError


class InstagramAccount(BaseModel):
    id: str = Field(pattern=r"^[0-9]{1,32}$")
    username: str = Field(min_length=1)

    @property
    def handle(self) -> str:
        return f"@{self.username}"


_ACCOUNTS = TypeAdapter(list[InstagramAccount])


def connected_accounts(credentials: OAuth2Credentials) -> list[InstagramAccount]:
    accounts = _ACCOUNTS.validate_python(credentials.metadata.get("accounts") or [])
    if not accounts:
        raise InstagramError(
            "This Instagram connection does not say which account it is for. "
            "Connect Instagram again.",
            401,
        )
    return accounts


def pick_account(accounts: list[InstagramAccount], wanted: str) -> InstagramAccount:
    """The account with that handle, or the only one when none is named. Never a
    guess: a message from the wrong account can't be taken back. IDs don't count,
    as a handle can be all digits and equal another account's ID."""
    name = wanted.strip().removeprefix("@").casefold()
    if not name and len(accounts) == 1:
        return accounts[0]
    for account in accounts:
        if name == account.username.casefold():
            return account
    handles = ", ".join(account.handle for account in accounts)
    if name:
        raise ValueError(
            f"This Instagram connection does not cover {wanted.strip()}. It covers "
            f"{handles}. To add an account, connect Instagram again and share it."
        )
    raise ValueError(
        f"This Instagram connection covers more than one account: {handles}. Put the "
        "one to use in `account`."
    )
