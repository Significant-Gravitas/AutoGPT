"""Read a Stripe object as plain data.

Apart from ``stripe_client``, which loads the monitoring and with it the database
module: the test conftest imports readers of this before it sets the database URL
that module reads once.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import stripe


def stripe_dict(
    value: stripe.StripeObject | Mapping[str, Any] | None,
) -> dict[str, Any]:
    """A Stripe object as the plain nested dict its JSON was; {} for None.

    A ``StripeObject`` is not a dict: it has no ``.get``, ``dict()`` refuses it
    and pydantic can't validate it. Decimals stay the strings Stripe sent.
    """
    if value is None:
        return {}
    if isinstance(value, stripe.StripeObject):
        return value.to_dict(for_json=True)
    return dict(value)
