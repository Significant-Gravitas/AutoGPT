"""Preview, seed and load-test accounts sign up at one domain, with addresses
nobody reads. Mail to them would damage sender reputation, and as MailerLite
subscribers they only fill the account up to its plan's limit."""

PREVIEW_EMAIL_DOMAIN = "previews.agpt.co"


def is_preview_address(email: str) -> bool:
    return email.strip().lower().endswith(f"@{PREVIEW_EMAIL_DOMAIN}")
