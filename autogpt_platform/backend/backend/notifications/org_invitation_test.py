"""The invitation email: who invited the reader, to which organization, and
one link to join, in both parts, in the shared service-email frame."""

import re
from datetime import date, datetime, time, timedelta, timezone
from html import unescape

import pytest

from backend.notifications.org_invitation import (
    MAX_SHOWN_NAME,
    OrgInvitationEmail,
    render_org_invitation_email,
)

JOIN_URL = "https://platform.example.com/org/invite/tok-123"
ADDRESS = "3rd Floor, 1 Ashley Road, Altrincham, WA14 2DT, UK"
ZERO_WIDTH_SPACE = chr(0x200B)


def _email(**overrides) -> OrgInvitationEmail:
    fields = {
        "recipient": "sam@example.com",
        "org_name": "Acme Inc",
        "inviter_name": "Jane Doe",
        "inviter_email": "jane@acme.test",
        "join_url": JOIN_URL,
        "expires_at": datetime(2026, 12, 29, 17, tzinfo=timezone.utc),
    }
    return OrgInvitationEmail(**{**fields, **overrides})


def test_it_names_the_inviter_and_the_organization():
    email = render_org_invitation_email(_email())
    html = unescape(email.html)

    assert email.subject == "Jane Doe invited you to join Acme Inc on AutoGPT"
    assert email.preheader == (
        "Join Acme Inc on AutoGPT. Open until Monday, December 28."
    )
    assert f"<title>{email.subject}</title>" in html
    assert ">INVITATION<" in html
    assert ">Jane Doe invited you to join Acme Inc<" in html
    assert email.text.startswith("Jane Doe invited you to join Acme Inc\n")
    for part in (html, email.text):
        assert (
            "AutoGPT is where Acme Inc works with Otto and a team of AI experts. "
            "You'll be a member, and Acme Inc pays for the work you do there."
        ) in part
        assert ("The invitation opens only for it, until Monday, December 28.") in part
        assert (
            "Jane Doe (jane@acme.test) sent this to sam@example.com. If you "
            "weren't expecting it, you can ignore this email."
        ) in part
    assert "Use this address:</b> sam@example.com." in html
    assert "Use this address: sam@example.com." in email.text


def test_the_only_join_link_is_the_invitations_in_both_parts():
    email = render_org_invitation_email(_email())

    in_text = re.findall(r"https?://\S+/org/invite/\S+", email.text)
    in_html = set(re.findall(r'href="([^"]*/org/invite/[^"]*)"', email.html))
    assert in_text == [JOIN_URL]
    assert in_html == {JOIN_URL}
    assert ">Join Acme Inc<" in email.html


def test_a_long_name_stays_off_the_button():
    email = render_org_invitation_email(
        _email(org_name="Northwind Trading and Logistics Holdings")
    )

    assert ">Join<" in email.html
    assert "\nJoin:\n" in email.text


@pytest.mark.parametrize(
    "is_admin, is_billing_manager, role",
    [
        (True, False, "an admin"),
        (False, True, "a billing manager"),
        (True, True, "an admin and billing manager"),
        (False, False, "a member"),
    ],
)
def test_it_says_the_role_the_invitation_gives(is_admin, is_billing_manager, role):
    email = render_org_invitation_email(
        _email(is_admin=is_admin, is_billing_manager=is_billing_manager)
    )

    for part in (unescape(email.html), email.text):
        assert f"You'll be {role}, and Acme Inc pays" in part


@pytest.mark.parametrize(
    "expires_at",
    [
        datetime(2026, 12, 29, 3, tzinfo=timezone.utc),
        datetime(2026, 12, 29, 17, tzinfo=timezone.utc),
        # Midnight in the last time zone, and the second before it.
        datetime(2026, 12, 29, 12, tzinfo=timezone.utc),
        datetime(2026, 12, 29, 11, 59, 59, tzinfo=timezone.utc),
        # The named day is in another month and year.
        datetime(2027, 1, 1, 17, tzinfo=timezone.utc),
    ],
)
def test_the_day_it_names_is_open_to_its_end_in_every_time_zone(expires_at):
    email = render_org_invitation_email(_email(expires_at=expires_at))

    named = re.search(r"only for it, until (\w+, \w+ \d+)\.", email.text)
    assert named
    day = next(
        day
        for day in (expires_at - timedelta(days=n) for n in range(4))
        if f"{day:%A, %B} {day.day}" == named[1]
    ).date()

    def end_of(day: date, hours: int) -> datetime:
        zone = timezone(timedelta(hours=hours))
        return datetime.combine(day + timedelta(days=1), time.min, zone)

    assert all(end_of(day, hours) <= expires_at for hours in range(-12, 15))
    # And it is the last such day.
    assert end_of(day + timedelta(days=1), -12) > expires_at


@pytest.mark.parametrize(
    "name, inviter_email, headline, closing",
    [
        (None, "jane@acme.test", "jane@acme.test invited you", "jane@acme.test sent"),
        (
            "jane@acme.test",
            "jane@acme.test",
            "jane@acme.test invited you",
            "jane@acme.test sent",
        ),
        (None, None, "You're invited", "Someone at Acme Inc sent"),
    ],
)
def test_an_inviter_without_a_name_is_shown_by_their_email(
    name, inviter_email, headline, closing
):
    email = render_org_invitation_email(
        _email(inviter_name=name, inviter_email=inviter_email)
    )

    assert email.subject.startswith(headline)
    assert email.text.startswith(f"{headline} to join Acme Inc\n")
    assert f"\n{closing} this to sam@example.com." in email.text


def test_a_name_stays_on_one_line_and_is_cut_short():
    email = render_org_invitation_email(
        _email(org_name="Acme\nInc\r\n  Bcc: x@y.z", inviter_name="J" * 200)
    )

    assert "\n" not in email.subject and "\r" not in email.subject
    assert "Acme Inc Bcc: x@y.z" in email.subject.replace(ZERO_WIDTH_SPACE, "")
    shown = email.subject.split(" invited you")[0]
    assert len(shown) == MAX_SHOWN_NAME
    assert shown.endswith("…")


@pytest.mark.parametrize(
    "names, linkable",
    [
        ({"org_name": "acme.example/login"}, ["acme.example"]),
        (
            {"org_name": "Visit https://evil.example now"},
            ["https://evil", "evil.example"],
        ),
        ({"inviter_name": "support@evil.example"}, ["support@evil", "evil.example"]),
        ({"inviter_name": "www.evil.example"}, ["www.evil", "evil.example"]),
    ],
    ids=["domain and path", "web address", "email address", "www name"],
)
def test_a_name_that_looks_like_an_address_is_never_linkable(names, linkable):
    """Mail clients link text that looks like a web or email address, and
    these names are whatever the inviter typed. They read the same, but no
    part of them is an address a client would link."""
    (name,) = names.values()
    email = render_org_invitation_email(_email(**names))
    html = unescape(email.html)

    for part in (html, email.text):
        assert name in part.replace(ZERO_WIDTH_SPACE, "")
    for part in (email.subject, email.preheader, html, email.text):
        for address in linkable:
            assert address not in part


def test_names_are_escaped_in_the_html_part():
    email = render_org_invitation_email(
        _email(org_name="<script>alert(1)</script>", inviter_name="<b>Jane</b>")
    )

    assert "<script>" not in email.html
    assert "&lt;script&gt;" in email.html
    assert "<b>Jane</b>" not in email.html


def test_it_uses_the_shared_frame_and_the_copy_rules():
    email = render_org_invitation_email(_email())
    html = unescape(email.html)

    assert email.html.startswith("<!doctype html>")
    assert ADDRESS in html and ADDRESS in email.text
    assert "<svg" not in email.html.lower()
    assert "mailto:" in email.html
    for part in (email.subject, email.preheader, html, email.text):
        assert "—" not in part and "–" not in part
        assert not re.search(r"\b(agents?|graphs?)\b", part, re.I)
