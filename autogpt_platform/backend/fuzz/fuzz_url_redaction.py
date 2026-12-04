"""The masking that keeps credentials in request URLs out of logs and Sentry,
from backend.util.url_redaction.

Property: a secret planted around fuzzed text never survives masking, in any
of four places:
0. a query value, in redact_url;
1. a path segment that is a credential (such as a webhook's id), in
   redact_url;
2. a WebSocket URL's token query value, quoted in a log line, in
   redact_urls_in_text;
3. a credential path segment of a full URL quoted in a log line, in
   redact_urls_in_text.

Input: byte 0 picks the place, byte 1 the credential path's prefix, byte 2
where the secret goes in the text; the rest is the text.
"""

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.util.url_redaction"):
    from backend.util.url_redaction import redact_url, redact_urls_in_text

SECRET = "SeCrEtVaLuE4242"  # pragma: allowlist secret
PREFIXES = (
    "/api/integrations/webhooks/",
    "/api/integrations/github/webhooks/",
    "/api/platform-linking/tokens/",
    "/api/platform-linking/user-tokens/",
    "/api/public/shared/",
    "/api/public/shared/chats/",
    "/api/invitations/",
    # The app's own paths; the ones above are the aliases older clients still send.
    "/api/internal/integrations/webhooks/",
    "/api/internal/integrations/github/webhooks/",
    "/api/internal/platform-linking/tokens/",
    "/api/internal/platform-linking/user-tokens/",
    "/api/internal/public/shared/",
    "/api/internal/public/shared/chats/",
    "/api/internal/invitations/",
)


def test_one_input(data: bytes) -> None:
    if len(data) < 3:
        return
    fuzzed = text(data[3:])
    # A secret already in the text could stay in it on purpose.
    if SECRET.lower() in fuzzed.lower():
        return
    split = data[2] % (len(fuzzed) + 1)
    before, after = fuzzed[:split], fuzzed[split:]
    prefix = PREFIXES[data[1] % len(PREFIXES)]
    match data[0] % 4:
        case 0:
            subject, masked = f"{before}?k={SECRET}{after}", redact_url
        case 1:
            subject, masked = f"{before}{prefix}{SECRET}{after}", redact_url
        case 2:
            subject = f"{before} /ws?token={SECRET} {after}"
            masked = redact_urls_in_text
        case _:
            subject = f"{before} https://h{prefix}{SECRET} {after}"
            masked = redact_urls_in_text
    if SECRET in (out := masked(subject)):
        raise AssertionError(f"Left the secret in {subject[:300]!r}: {out[:300]!r}")


if __name__ == "__main__":
    fuzz(test_one_input)
