"""The email that invites someone into a team organization: who invited them,
to which organization, and the link that lets them join, through the shared
service-email kit. Sent to an address that may have no account yet."""

from pydantic import BaseModel

from backend.notifications.renderer import RenderedEmail, build_urls, otto_asset_url
from backend.notifications.template_env import create_body_environment
from backend.util.settings import Settings

settings = Settings()
_html_env = create_body_environment(autoescape=True)
_text_env = create_body_environment(autoescape=False)

# A name longer than this is cut short in the email: the subject line and the
# headline both carry it.
MAX_SHOWN_NAME = 80


class OrgInvitationEmail(BaseModel):
    recipient: str
    org_name: str
    # As the product shows a person: their name, else their email.
    inviter_name: str | None
    inviter_email: str | None
    join_url: str
    is_admin: bool = False
    is_billing_manager: bool = False
    expires_in_days: int


def render_org_invitation_email(invitation: OrgInvitationEmail) -> RenderedEmail:
    org = _shown(invitation.org_name)
    inviter = _inviter_line(invitation.inviter_name, invitation.inviter_email)
    who = _shown(invitation.inviter_name or invitation.inviter_email or "")
    subject = (
        f"{who} invited you to join {org} on AutoGPT"
        if who
        else f"You're invited to join {org} on AutoGPT"
    )
    assets = settings.config.email_asset_base_url.rstrip("/")
    context = {
        "subject": subject,
        "preheader": f"Accept the invitation to join {org} on AutoGPT.",
        "intro": _intro(inviter, org, invitation),
        "org": org,
        "inviter": who or "Someone",
        "recipient": invitation.recipient,
        "join_url": invitation.join_url,
        "expiry": _days(invitation.expires_in_days),
        "assets": assets,
        "otto_asset_url": otto_asset_url(assets),
        "urls": build_urls(""),
        "inbox": settings.config.billing_reply_to_email,
    }
    return RenderedEmail(
        subject=subject,
        preheader=context["preheader"],
        html=_html_env.get_template("org_invitation.html.j2").render(**context),
        text=_text_env.get_template("org_invitation.txt.j2").render(**context).strip(),
    )


def _intro(inviter: str, org: str, invitation: OrgInvitationEmail) -> str:
    sender = inviter or "Someone"
    return f"{sender} invited you to join {org} on AutoGPT{_as_role(invitation)}."


def _as_role(invitation: OrgInvitationEmail) -> str:
    if invitation.is_admin and invitation.is_billing_manager:
        return " as an admin and billing manager"
    if invitation.is_admin:
        return " as an admin"
    if invitation.is_billing_manager:
        return " as a billing manager"
    return ""


def _inviter_line(name: str | None, email: str | None) -> str:
    """The inviter as the members list shows them: their name with their
    email beside it, or whichever of the two there is."""
    shown_name = _shown(name or "")
    shown_email = _shown(email or "")
    if shown_name and shown_email and shown_name != shown_email:
        return f"{shown_name} ({shown_email})"
    return shown_name or shown_email


def _shown(text: str) -> str:
    """One line, cut short: an organization's or person's name goes into the
    subject line, so it never carries a line break."""
    line = " ".join(text.split())
    if len(line) <= MAX_SHOWN_NAME:
        return line
    return line[: MAX_SHOWN_NAME - 1].rstrip() + "…"


def _days(days: int) -> str:
    return "1 day" if days == 1 else f"{days} days"
