"""What the end-to-end tests of an automatic top-up whose activation finds the
pool busy share: a fake Stripe, served over HTTP from the test's process, at the
API base the database manager here sends its Stripe calls to (`FakeStripe`),
and that database manager, with a pool of three connections, credits on, and
its credit errors written where a test reads them (`TopUpDatabaseManager`)."""

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import stripe

from backend.data import credit, stripe_client
from backend.data.db_manager import DatabaseManager
from backend.data.db_pool_busy_e2e_test_support import (
    HELD_SECONDS,
    SmallPoolDatabaseManager,
    SmallPoolDatabaseManagerClient,
)

PORT = 18987
# The fake takes a test key only, as Stripe's test mode does.
STRIPE_KEY = "sk_test_top_up_pool"  # pragma: allowlist secret
# Where the database manager here writes its credit errors, in its steps folder.
CREDIT_ERRORS = "credit-errors.log"


class FakeStripe:
    """Stripe's API as an automatic top-up calls it: each customer has one
    card, and a charge on it succeeds. Each charge is recorded as it comes
    (`charges`) and answered only once the test lets it (`answer`), so the
    test can take the pool in between."""

    def __init__(self) -> None:
        self.charges: list[dict[str, str]] = []
        self._answers: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def open(self) -> None:
        self._thread.start()

    def close(self) -> None:
        for answer in self._answers.values():
            answer.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=10)

    def charged(self, customer: str) -> int:
        """How many charges *customer*'s card has had."""
        return len(self.payments(customer))

    def payments(self, customer: str) -> list[str]:
        """The payments *customer*'s card was charged, by their ids."""
        with self._lock:
            return [c["id"] for c in self.charges if c.get("customer") == customer]

    def answer(self, customer: str) -> None:
        """Answer *customer*'s charges, the one held and any after it."""
        self._answer_for(customer).set()

    def payment_intent(self, form: dict[str, str]) -> dict[str, Any]:
        """A charge as Stripe answers it, once the test lets it be answered."""
        customer = form.get("customer", "")
        with self._lock:
            payment = f"pi_top_up_{len(self.charges) + 1}"
            self.charges.append({**form, "id": payment})
        self._answer_for(customer).wait(HELD_SECONDS)
        return {
            "id": payment,
            "object": "payment_intent",
            "status": "succeeded",
            "amount": int(form.get("amount", "0")),
            "currency": form.get("currency", "usd"),
            "customer": customer,
            "payment_method": form.get("payment_method"),
            "livemode": False,
        }

    def _answer_for(self, customer: str) -> threading.Event:
        with self._lock:
            return self._answers.setdefault(customer, threading.Event())


def card(customer: str) -> dict[str, Any]:
    """The one card the fake keeps on file for *customer*."""
    return {
        "id": f"pm_card_{customer}",
        "object": "payment_method",
        "type": "card",
        "customer": customer,
        "card": {"brand": "visa", "last4": "4242", "exp_month": 12, "exp_year": 2040},
        "livemode": False,
    }


def _handler(fake: FakeStripe) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path != "/v1/payment_methods":
                return self._unserved()
            customer = parse_qs(url.query).get("customer", [""])[0]
            self._send(
                200,
                {
                    "object": "list",
                    "url": "/v1/payment_methods",
                    "has_more": False,
                    "data": [card(customer)],
                },
            )

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/v1/payment_intents":
                return self._unserved()
            length = int(self.headers.get("Content-Length") or 0)
            fields = parse_qs(self.rfile.read(length).decode())
            self._send(
                200,
                fake.payment_intent({key: value[0] for key, value in fields.items()}),
            )

        def _unserved(self) -> None:
            self._send(
                404,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"Not modelled: {self.command} {self.path}",
                    }
                },
            )

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            """Quiet: the test reads the charges, not a request log."""

    return Handler


class TopUpDatabaseManager(SmallPoolDatabaseManager):
    """`SmallPoolDatabaseManager` on a port of its own, with credits on, its
    Stripe calls sent to the fake at *stripe_url*, and the errors its credit
    code logs written to `CREDIT_ERRORS` in *steps*."""

    # A service serves the methods its own class names, so name these.
    spend_credits = vars(DatabaseManager)["spend_credits"]
    held_read = SmallPoolDatabaseManager.held_read

    def __init__(self, steps: str, stripe_url: str) -> None:
        super().__init__(steps)
        self.stripe_url = stripe_url

    @classmethod
    def get_port(cls) -> int:
        return PORT

    def before_threads(self) -> None:
        stripe.api_key = STRIPE_KEY
        stripe.api_base = self.stripe_url
        # The fake holds the charge while the test takes the pool, so the 30 s a
        # Stripe call gets in production would race the test's setup on a slow
        # runner; the fake's own hold is the bound here.
        stripe_client.DEFAULT_TIMEOUT_SECONDS = 2 * HELD_SECONDS
        credit.settings.config.enable_credit = True
        errors = logging.FileHandler(Path(self.steps) / CREDIT_ERRORS)
        errors.setLevel(logging.ERROR)
        logging.getLogger(credit.__name__).addHandler(errors)
        super().before_threads()


class TopUpDatabaseManagerClient(SmallPoolDatabaseManagerClient):
    @classmethod
    def get_service_type(cls):
        return TopUpDatabaseManager
