"""Result of a webhook cleanup. It imports nothing from the backend, so the
managers, their utilities and the router can all import it at module level."""

from strenum import StrEnum


class WebhookCleanup(StrEnum):
    """A cleanup the provider could not confirm, so it may still have the hook.

    For example GitHub answers 404 once the credentials lose access to the repo,
    Stripe can refuse the delete, and legacy Slant3D hooks must be removed by hand.
    """

    UNCONFIRMED = "unconfirmed"
    """The local record was removed."""
    KEPT_UNCONFIRMED = "kept_unconfirmed"
    """A trigger attached during the provider call, so the local record was kept."""


def local_record_removed(result: "bool | WebhookCleanup") -> bool:
    """Whether `prune_webhook_if_dangling` removed the local record."""
    return result is True or result is WebhookCleanup.UNCONFIRMED
