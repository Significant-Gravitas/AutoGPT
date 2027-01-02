import asyncio
import smtplib
import socket
import ssl
from collections.abc import Sequence
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Literal

from pydantic import BaseModel, ConfigDict, SecretStr

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks._person import PersonUse
from backend.blocks.helpers.host_bound_login import login_may_go_to
from backend.blocks.helpers.smtp import (
    PinnedSMTP,
    SMTPDeadline,
    SMTPDeadlinePassed,
    verified_tls_context,
)
from backend.data.credential_scope import ServerTarget
from backend.data.model import (
    CredentialsField,
    CredentialsMetaInput,
    SchemaField,
    UserPasswordCredentials,
)
from backend.integrations.providers import ProviderName
from backend.util.request import resolve_and_check_blocked

TEST_SMTP_SERVER = "203.0.113.7"  # RFC 5737 documentation address.
TEST_CREDENTIALS = UserPasswordCredentials(
    id="01234567-89ab-cdef-0123-456789abcdef",
    provider="smtp",
    username=SecretStr("mock-smtp-username"),
    password=SecretStr("mock-smtp-password"),
    scope=f"smtp://{TEST_SMTP_SERVER}",
    title="Mock SMTP credentials",
)

TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}
SMTPCredentials = UserPasswordCredentials
# RFC 5322's limit on a line, for a header value before it is folded.
MAX_EMAIL_HEADER_LENGTH = 998
SMTPCredentialsInput = CredentialsMetaInput[
    Literal[ProviderName.SMTP],
    Literal["user_password"],
]


def SMTPCredentialsField() -> SMTPCredentialsInput:
    return CredentialsField(
        description="The SMTP integration requires a username and password.",
    )


class SMTPConfig(BaseModel):
    smtp_server: str = SchemaField(description="SMTP server address")
    smtp_port: int = SchemaField(default=25, description="SMTP port number")

    model_config = ConfigDict(title="SMTP Config")


class SendEmailBlock(Block):
    # Asks whether a saved login may go to the server.
    person_use = PersonUse.NOTHING_OF_THEIRS

    class Input(BlockSchemaInput):
        to_email: str = SchemaField(
            description="Recipient email address",
            placeholder="recipient@example.com",
            max_length=MAX_EMAIL_HEADER_LENGTH,
        )
        subject: str = SchemaField(
            description="Subject of the email",
            placeholder="Enter the email subject",
            max_length=MAX_EMAIL_HEADER_LENGTH,
        )
        body: str = SchemaField(
            description="Body of the email", placeholder="Enter the email body"
        )
        config: SMTPConfig = SchemaField(
            description=(
                "SMTP server configuration. The port must be one of "
                "25, 465, 587, or 2525."
            )
        )
        credentials: SMTPCredentialsInput = SMTPCredentialsField()

    class Output(BlockSchemaOutput):
        status: str = SchemaField(description="Status of the email sending operation")
        error: str = SchemaField(
            description="Error message if the email sending failed"
        )

    def __init__(self):
        super().__init__(
            id="4335878a-394e-4e67-adf2-919877ff49ae",
            description="This block sends an email using the provided SMTP credentials.",
            categories={BlockCategory.OUTPUT},
            input_schema=SendEmailBlock.Input,
            output_schema=SendEmailBlock.Output,
            test_input={
                "to_email": "recipient@example.com",
                "subject": "Test Email",
                "body": "This is a test email.",
                "config": {
                    "smtp_server": TEST_SMTP_SERVER,
                    "smtp_port": 25,
                },
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("status", "Email sent successfully")],
            test_mock={"send_email": lambda *args, **kwargs: "Email sent successfully"},
            effect=BlockEffect.EXTERNAL,
        )

    ALLOWED_SMTP_PORTS = {25, 465, 587, 2525}
    SMTP_TIMEOUT_SECONDS = 30  # one connection attempt, read or write
    SMTP_DEADLINE_SECONDS = 120  # the whole conversation

    @staticmethod
    def send_email(
        config: SMTPConfig,
        to_email: str,
        subject: str,
        body: str,
        credentials: SMTPCredentials,
        *,
        addresses: Sequence[str],
        deadline: SMTPDeadline,
    ) -> str:
        """Send through ``config.smtp_server``, connecting only to ``addresses``,
        the IP addresses its name was checked to resolve to. Blocks until done."""
        smtp_server = config.smtp_server
        smtp_port = config.smtp_port
        smtp_username = credentials.username.get_secret_value()
        smtp_password = credentials.password.get_secret_value()
        if len(smtp_username) > MAX_EMAIL_HEADER_LENGTH:
            raise ValueError(
                "The SMTP username is used as the sender's address, which can be "
                f"at most {MAX_EMAIL_HEADER_LENGTH} characters long."
            )

        msg = MIMEMultipart()
        msg["From"] = smtp_username
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        try:
            tls_context = verified_tls_context()
            implicit_tls = smtp_port == smtplib.SMTP_SSL_PORT
            with PinnedSMTP(
                smtp_server,
                smtp_port,
                addresses,
                timeout=SendEmailBlock.SMTP_TIMEOUT_SECONDS,
                deadline=deadline,
                implicit_tls_context=tls_context if implicit_tls else None,
            ) as server:
                if not implicit_tls:
                    server.starttls(context=tls_context)
                try:
                    server.login(smtp_username, smtp_password)
                except smtplib.SMTPNotSupportedError as exc:
                    raise ValueError(
                        f"SMTP server '{smtp_server}' does not support authentication "
                        f"on port {smtp_port}. Check your provider's SMTP settings."
                    ) from exc
                server.sendmail(smtp_username, to_email, msg.as_string())
        finally:
            deadline.release()

        return "Email sent successfully"

    async def run(
        self,
        input_data: Input,
        *,
        credentials: SMTPCredentials,
        user_id: str | None = None,
        graph_id: str | None = None,
        graph_version: int | None = None,
        **kwargs,
    ) -> BlockOutput:
        try:
            # --- SSRF Protection ---
            smtp_port = input_data.config.smtp_port
            if smtp_port not in self.ALLOWED_SMTP_PORTS:
                yield "error", (
                    f"SMTP port {smtp_port} is not allowed. "
                    f"Allowed ports: {sorted(self.ALLOWED_SMTP_PORTS)}"
                )
                return

            # A saved login is only sent to the server its scope names.
            if not await login_may_go_to(
                credentials,
                ServerTarget(
                    scheme="smtp", host=input_data.config.smtp_server, port=smtp_port
                ),
                user_id=user_id,
                graph_id=graph_id,
                graph_version=graph_version,
            ):
                yield "error", _refusal(
                    credentials,
                    f"'{input_data.config.smtp_server}' on port {smtp_port}",
                )
                return

            addresses = await resolve_and_check_blocked(input_data.config.smtp_server)

            status = await self._send_in_thread(input_data, credentials, addresses)
            yield "status", status
        except SMTPDeadlinePassed:
            yield "error", (
                f"SMTP server '{input_data.config.smtp_server}' on port "
                f"{input_data.config.smtp_port} did not finish within "
                f"{self.SMTP_DEADLINE_SECONDS} seconds."
            )
        except socket.gaierror:
            yield "error", (
                f"Cannot connect to SMTP server '{input_data.config.smtp_server}'. "
                "Please verify the server address is correct."
            )
        except socket.timeout:
            yield "error", (
                f"Connection timeout to '{input_data.config.smtp_server}' "
                f"on port {input_data.config.smtp_port}. "
                "The server may be down or unreachable."
            )
        except ConnectionRefusedError:
            yield "error", (
                f"Connection refused to '{input_data.config.smtp_server}' "
                f"on port {input_data.config.smtp_port}. "
                "Common SMTP ports are: 587 (TLS), 465 (SSL), 25 (plain). "
                "Please verify the port is correct."
            )
        except smtplib.SMTPNotSupportedError:
            yield "error", (
                f"STARTTLS not supported by server '{input_data.config.smtp_server}'. "
                "Try using port 465 for SSL or port 25 for unencrypted connection."
            )
        except ssl.SSLCertVerificationError as e:
            yield "error", (
                "The TLS certificate of SMTP server "
                f"'{input_data.config.smtp_server}' could not be verified: "
                f"{e.verify_message.rstrip('.')}. The server must present a "
                "valid certificate for that name."
            )
        except ssl.SSLError as e:
            yield "error", (
                f"SSL/TLS error when connecting to '{input_data.config.smtp_server}': {str(e)}. "
                "The server may require a different security protocol."
            )
        except smtplib.SMTPAuthenticationError:
            yield "error", (
                "Authentication failed. Please verify your username and password are correct."
            )
        except smtplib.SMTPRecipientsRefused:
            yield "error", (
                f"Recipient email address '{input_data.to_email}' was rejected by the server. "
                "Please verify the email address is valid."
            )
        except smtplib.SMTPSenderRefused:
            yield "error", (
                "Sender email address defined in the credentials that where used"
                "was rejected by the server. "
                "Please verify your account is authorized to send emails."
            )
        except smtplib.SMTPConnectError:
            yield "error", (
                f"Cannot connect to SMTP server '{input_data.config.smtp_server}' "
                f"on port {input_data.config.smtp_port}."
            )
        except smtplib.SMTPServerDisconnected:
            yield "error", (
                f"SMTP server '{input_data.config.smtp_server}' "
                "disconnected unexpectedly."
            )
        except smtplib.SMTPDataError as e:
            yield "error", f"Email data rejected by server: {str(e)}"
        except smtplib.SMTPResponseException:
            yield "error", (
                f"SMTP server '{input_data.config.smtp_server}' rejected the "
                "request. Please verify the server address and port."
            )
        except ValueError as e:
            yield "error", str(e)
        except Exception as e:
            raise e

    async def _send_in_thread(
        self,
        input_data: Input,
        credentials: SMTPCredentials,
        addresses: list[str],
    ) -> str:
        """Run ``send_email`` in a worker thread, within ``SMTP_DEADLINE_SECONDS``.

        On the event loop it would hold every other node running there until the
        server finished. Stopping the run ends the conversation too.
        """
        deadline = SMTPDeadline(self.SMTP_DEADLINE_SECONDS)
        timer = asyncio.get_running_loop().call_later(
            self.SMTP_DEADLINE_SECONDS, deadline.expire
        )
        try:
            return await asyncio.to_thread(
                self.send_email,
                config=input_data.config,
                to_email=input_data.to_email,
                subject=input_data.subject,
                body=input_data.body,
                credentials=credentials,
                addresses=addresses,
                deadline=deadline,
            )
        except asyncio.CancelledError:
            deadline.expire()
            raise
        except Exception as e:
            if deadline.expired:
                raise SMTPDeadlinePassed() from e
            raise
        finally:
            timer.cancel()


def _refusal(credentials: SMTPCredentials, server: str) -> str:
    if credentials.scope is None:
        why = (
            "were saved without a server, so they can only be used in workflows "
            "you saved yourself"
        )
    else:
        why = f"are saved for a different server than this workflow's ({server})"
    return (
        f"The selected SMTP credentials {why}, so they were not sent. Each saved "
        "login is only sent to the server it was saved for; check which server "
        "your saved SMTP logins are for."
    )
