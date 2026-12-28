"""An invitation goes to one address, stored as the invitee's pending list
matches it: lowercase, without the spaces around it. A list of addresses, a
display name, quoting or a line break is refused before anything is stored or
sent. Any domain is accepted, reserved ones included, as a self-hosted
deployment's accounts may use them."""

import pydantic
import pytest

from backend.api.features.orgs.model import CreateInvitationRequest


@pytest.mark.parametrize(
    "given, stored",
    [
        ("new@example.com", "new@example.com"),
        ("  New.Person@Example.COM ", "new.person@example.com"),
        ("someone@corp.local", "someone@corp.local"),
    ],
)
def test_one_address_is_stored_as_the_invitee_list_reads_it(given: str, stored: str):
    assert CreateInvitationRequest(email=given).email == stored


@pytest.mark.parametrize(
    "given",
    [
        "a@example.com, b@example.com",
        "a@example.com;b@example.com",
        "Someone <a@example.com>",
        "a@example.com\nb@example.com",
        '"a b"@example.com',
        "a@@example.com",
        "a@b@example.com",
        "no-at-sign",
        "@example.com",
        "a@",
        "   ",
    ],
)
def test_anything_but_one_plain_address_is_refused(given: str):
    with pytest.raises(pydantic.ValidationError):
        CreateInvitationRequest(email=given)
