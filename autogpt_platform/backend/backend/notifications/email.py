"""Postmark delivery for the notification families.

Everything goes out on a transactional stream, separate from marketing mail
(which the platform does not send at all — the onboarding tour and the monthly
changelog are MailerLite's). Every message carries a plain-text MIME part built
from the same data model. Product notifications carry one-click
List-Unsubscribe headers; billing, auth and internal Ops mail do not.

Each message is tagged with what it is (the notification type, ``auth`` or
``owner_email``).
Postmark echoes the tag in its delivery, open, click and bounce webhooks,
which ``api/features/postmark`` turns into PostHog events. Every message also
says whether Postmark tracks its opens and clicks, so the stream's own default
never decides: notification mail follows ``postmark_track_opens_and_clicks``,
and auth mail is never tracked, since its links carry sign-in tokens, nor is
mail a user's run sends them, whose links are their own.
"""

import asyncio
import logging
from typing import Any

import httpx
from postmarker.core import PostmarkClient
from postmarker.exceptions import ClientError
from postmarker.models.emails import EmailManager
from prisma.enums import NotificationType
from requests import RequestException

from backend.data.notifications import (
    BaseNotificationData,
    DeliveryStream,
    get_delivery_stream,
    supports_list_unsubscribe,
)
from backend.notifications.renderer import EmailUrls, RenderedEmail, build_urls, render
from backend.util.exceptions import MissingConfigError
from backend.util.settings import (
    POSTMARK_DEFAULT_API_URL,
    AppEnvironment,
    BehaveAs,
    Settings,
)

logger = logging.getLogger(__name__)
settings = Settings()

# Bounds how long one send can hold a thread-pool worker.
POSTMARK_TIMEOUT_SECONDS = 30
# A sign-up waits on this lookup, so it gives up long before a send would.
SUPPRESSION_LOOKUP_TIMEOUT_SECONDS = 2

# Postmark error codes that will never succeed on retry: 300 is a malformed
# request (bad address), 406 an inactive recipient (hard bounce, spam
# complaint or suppression).
PERMANENT_POSTMARK_ERROR_CODES = frozenset({300, 406})

# Postmark tag for Better Auth's emails, which are not notifications.
AUTH_EMAIL_TAG = "auth"
# Postmark tag for SendEmailToMeBlock's emails to the account owner.
OWNER_EMAIL_TAG = "owner_email"
# Postmark tag for the email that invites someone into an organization.
ORG_INVITATION_EMAIL_TAG = "org_invitation"


class TypedPostmarkClient(PostmarkClient):
    """Workaround so the type checker sees `emails`; the Postmark library ships
    no annotations."""

    emails: EmailManager


class EmailSender:
    def __init__(self):
        self._http_client: httpx.AsyncClient | None = None
        self.server_token = settings.secrets.postmark_server_api_token
        # Where `_send` posts a notification: the API both clients below use.
        self._email_url = ""
        if self.server_token:
            api_url = _postmark_api_url()
            self._email_url = f"{api_url}email"
            self.postmark = TypedPostmarkClient(
                server_token=self.server_token,
                # postmarker defaults to no timeout, which hands `requests` an
                # unbounded wait. Every send occupies a thread-pool worker, so a
                # hung Postmark call would otherwise exhaust the pool.
                timeout=POSTMARK_TIMEOUT_SECONDS,
                root_api_url=api_url,
            )
            self.postmark_lookups = TypedPostmarkClient(
                server_token=settings.secrets.postmark_server_api_token,
                timeout=SUPPRESSION_LOOKUP_TIMEOUT_SECONDS,
                root_api_url=api_url,
            )
            # A redirect would carry the server token to wherever it points.
            for client in (self.postmark, self.postmark_lookups):
                client.session.max_redirects = 0
        elif _is_hosted_production():
            raise MissingConfigError(
                "POSTMARK_SERVER_API_TOKEN is not set. Production (APP_ENV=prod, "
                "BEHAVE_AS=cloud) sends all of its email through Postmark, so the "
                "notification service won't start without it."
            )
        else:
            logger.warning(
                "Postmark server API token not found, email sending disabled"
            )
            self.postmark = None
            self.postmark_lookups = None

    async def send_notification(
        self,
        notification_type: NotificationType,
        user_email: str,
        data: BaseNotificationData,
        unsubscribe_link: str,
        volume_links: dict[str, str] | None = None,
        first_name: str | None = None,
    ) -> None:
        """Render and send one notification. Raises on delivery failure so the
        queue consumer's retry-with-backoff can recover."""
        urls = build_urls(unsubscribe_link, volume_links)
        email = render(notification_type, data, user_email, urls, first_name=first_name)
        await self._deliver(notification_type, user_email, email, urls)

    async def _deliver(
        self,
        notification_type: NotificationType,
        user_email: str,
        email: RenderedEmail,
        urls: EmailUrls,
    ) -> None:
        headers = (
            {
                "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
                "List-Unsubscribe": f"<{urls.unsubscribe}>",
            }
            if supports_list_unsubscribe(notification_type)
            else None
        )
        stream = get_delivery_stream(notification_type)
        await self._send(
            user_email=user_email,
            tag=notification_type.value.lower(),
            sender=_sender_for(stream),
            reply_to=_reply_to_for(stream),
            subject=email.subject,
            html_body=email.html,
            text_body=email.text,
            headers=headers,
        )

    def send_email_or_raise(
        self,
        user_email: str,
        subject: str,
        body: str,
        text_body: str | None = None,
        reply_to: str | None = None,
        tag: str = AUTH_EMAIL_TAG,
    ) -> None:
        """Send a one-off transactional email (e.g. Better Auth password-reset
        and verification links, or an organization invitation) with no
        notification templating or preference gating. Raises if the Postmark
        client is not configured so callers can surface the failure instead of
        silently dropping the email. Fake preview recipients are intentionally
        skipped. ``tag`` says what the email is, for Postmark's webhooks."""
        if _suppress_preview_email(user_email):
            return
        if not self.postmark:
            raise RuntimeError("Postmark is not configured; cannot send email")
        self.postmark.emails.send(
            From=settings.config.postmark_sender_email,
            ReplyTo=reply_to,
            To=user_email,
            Subject=subject,
            HtmlBody=body,
            TextBody=text_body,
            MessageStream=settings.config.postmark_transactional_stream,
            Tag=tag,
            # A reset, verification or invitation link holds a token; link
            # tracking would route it through Postmark's redirect and into the
            # click webhook.
            **_tracking(False),
        )

    def is_suppressed(self, user_email: str) -> bool:
        """Whether Postmark has marked this address inactive (a hard bounce,
        spam complaint or manual suppression), so a send to it would be refused.
        False when Postmark isn't configured or doesn't answer: the lookup must
        never block a sign-up."""
        if not self.postmark_lookups:
            return False
        stream = settings.config.postmark_transactional_stream
        try:
            found = self.postmark_lookups.call(
                "GET",
                f"message-streams/{stream}/suppressions/dump",
                EmailAddress=user_email,
            )
        except (ClientError, RequestException, ValueError) as e:
            logger.warning(f"Postmark suppression lookup failed: {type(e).__name__}")
            return False
        return any(
            entry.get("EmailAddress", "").lower() == user_email.lower()
            for entry in found.get("Suppressions", [])
        )

    async def send_owner_email(
        self,
        user_email: str,
        email: RenderedEmail,
        attachments: list[dict[str, str]],
    ) -> None:
        """Raises when Postmark is not configured: the run that asked for this
        reports a failure instead of a send that never happened.

        Sent through postmarker, whose ``ClientError`` (refused) and
        ``RequestException`` (outcome unknown) the caller tells apart."""
        if _suppress_preview_email(user_email):
            return
        if not self.postmark:
            raise RuntimeError("Email sending isn't set up on this server.")
        # postmarker's send is a blocking HTTP call; keep it off the event loop.
        await asyncio.to_thread(
            self.postmark.emails.send,
            From=_sender_for(DeliveryStream.PRODUCT),
            ReplyTo=_reply_to_for(DeliveryStream.PRODUCT),
            To=user_email,
            Subject=email.subject,
            HtmlBody=email.html,
            TextBody=email.text,
            MessageStream=settings.config.postmark_transactional_stream,
            Attachments=attachments,
            Tag=OWNER_EMAIL_TAG,
            # Its links are the user's own, and can carry their tokens.
            **_tracking(False),
        )

    async def _send(
        self,
        user_email: str,
        tag: str,
        sender: str,
        subject: str,
        html_body: str,
        text_body: str,
        headers: dict[str, str] | None,
        reply_to: str | None = None,
    ) -> None:
        """Post one notification to Postmark. Raises when it can't be sent, so no
        caller reports a message that never went. Over httpx rather than
        postmarker's blocking client: a delivery cancelled mid-send (its
        access revoked) stops the request too. A refusal raises postmarker's
        ``ClientError`` all the same, with Postmark's error code.

        An install without Postmark skips it: production refuses to start
        without one (``__init__``), and every other install runs without email."""
        if _suppress_preview_email(user_email):
            return
        if not self.server_token:
            logger.warning("Email tried to send without Postmark configured")
            return
        logger.debug("Sending email to %s with subject %s", user_email, subject)
        payload: dict[str, object] = {
            "From": sender,
            "To": user_email,
            "Subject": subject,
            "HtmlBody": html_body,
            "TextBody": text_body,
            "MessageStream": settings.config.postmark_transactional_stream,
            "Tag": tag,
            **_tracking(settings.config.postmark_track_opens_and_clicks),
        }
        if reply_to:
            payload["ReplyTo"] = reply_to
        if headers:
            payload["Headers"] = [
                {"Name": name, "Value": value} for name, value in headers.items()
            ]

        client = self._http_client
        if client is None:
            client = httpx.AsyncClient(timeout=POSTMARK_TIMEOUT_SECONDS)
            self._http_client = client
        response = await client.post(
            self._email_url,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "X-Postmark-Server-Token": self.server_token,
            },
            json=payload,
        )
        if response.is_client_error and (code := _postmark_error_code(response)):
            # Postmark's message names the address; keep it out of our logs.
            raise ClientError(
                f"Postmark refused the notification email (error {code})",
                error_code=code,
            )
        response.raise_for_status()
        result = response.json()
        if result.get("ErrorCode") != 0:
            raise RuntimeError("Postmark rejected the notification email")

    async def close(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None


def is_permanent_refusal(error: ClientError) -> bool:
    return error.error_code in PERMANENT_POSTMARK_ERROR_CODES


def _postmark_error_code(response: httpx.Response) -> int | None:
    try:
        body = response.json()
    except ValueError:
        return None
    code = body.get("ErrorCode") if isinstance(body, dict) else None
    return code if isinstance(code, int) else None


def _is_hosted_production() -> bool:
    """BEHAVE_AS=cloud alone doesn't mean AutoGPT's own hosting: the
    single-container image runs APP_ENV=dev, and a multi-user install of it
    sets BEHAVE_AS=cloud, often without email."""
    return (
        settings.config.app_env == AppEnvironment.PRODUCTION
        and settings.config.behave_as == BehaveAs.CLOUD
    )


def _postmark_api_url() -> str:
    """Where every Postmark request goes: both clients, and the notifications
    `_send` posts itself. Hosted production sends only to Postmark itself: any
    other root, https or not, would be handed the server token and every reset
    and verification link, so the notification service refuses to start. Other
    installs may name a relay or a fake."""
    api_url = settings.config.postmark_api_url
    if api_url == POSTMARK_DEFAULT_API_URL:
        return api_url
    if _is_hosted_production():
        raise MissingConfigError(
            f"POSTMARK_API_URL must be Postmark's own API ({POSTMARK_DEFAULT_API_URL})"
            " in production (APP_ENV=prod, BEHAVE_AS=cloud): any other root would"
            " be sent the server token and every auth email. Unset it."
        )
    logger.warning(f"Postmark API requests go to {api_url}, not Postmark")
    return api_url


def _suppress_preview_email(user_email: str) -> bool:
    """Preview accounts have fake addresses that would damage sender reputation."""
    if not user_email.strip().lower().endswith("@previews.agpt.co"):
        return False
    logger.info("Skipping transactional email to the preview recipient domain")
    return True


def _tracking(enabled: bool) -> dict[str, Any]:
    """Postmark's per-message tracking fields. Links are rewritten in the
    HTML part only: a rewritten link in the plain-text part is a long opaque
    redirect a reader can't check before following."""
    if enabled:
        return {"TrackOpens": True, "TrackLinks": "HtmlOnly"}
    return {"TrackOpens": False, "TrackLinks": "None"}


def _sender_for(stream: DeliveryStream) -> str:
    return {
        DeliveryStream.BILLING: settings.config.billing_sender_email,
        DeliveryStream.PRODUCT: settings.config.product_sender_email,
        DeliveryStream.OPS: settings.config.ops_sender_email,
    }[stream]


def _reply_to_for(stream: DeliveryStream) -> str | None:
    return {
        DeliveryStream.BILLING: settings.config.billing_reply_to_email,
        DeliveryStream.PRODUCT: settings.config.product_reply_to_email,
        DeliveryStream.OPS: None,
    }[stream]
