"""Reading a saved connection's row: what is in it, or why it can't be read."""

from collections.abc import Iterable, Iterator

from prisma.models import IntegrationCredential
from pydantic import ValidationError

from backend.api.utils.validation_errors import describe_validation_error
from backend.data.model import CREDENTIALS_ADAPTER, Credentials, bare_token
from backend.integrations.providers import canonical_provider
from backend.util.encryption import JSONCryptor


def read_saved_credentials(
    row: IntegrationCredential, cryptor: JSONCryptor
) -> tuple[Credentials | None, str]:
    """None when the row can't be read, and why not: with the fields that failed,
    never what was in them, which the error's own text can quote. None with no reason
    when nothing is saved in it any more."""
    if not row.encryptedPayload:
        return None, ""
    data = cryptor.decrypt(row.encryptedPayload)
    if not data:
        return None, "it can't be decrypted"
    try:
        return CREDENTIALS_ADAPTER.validate_python(data), ""
    except ValidationError as e:
        return None, describe_validation_error(e)
    except Exception as e:
        return None, type(e).__name__


def saved_tokens(
    rows: Iterable[IntegrationCredential], provider: str
) -> Iterator[tuple[str, str | None, str]]:
    """The id and the token of each of *rows* that is *provider*'s, and why not when
    it can't be read. One with nothing saved any more is left out, and so is a kind of
    login that has no token."""
    cryptor = JSONCryptor()
    for row in rows:
        if canonical_provider(row.provider) != provider:
            continue
        saved, why_not = read_saved_credentials(row, cryptor)
        token = bare_token(saved) if saved else None
        if token or why_not:
            yield row.id, token, why_not
