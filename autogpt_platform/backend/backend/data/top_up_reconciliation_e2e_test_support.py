"""A fake Stripe for the end-to-end tests of paid top-ups whose credits were
never activated (`top_up_reconciliation_e2e_test`), served over HTTP from the
test's own process at the API base the Stripe SDK is pointed at.

It models what those flows call: each customer's one card (or none),
off-session charges (succeeded, or, for a customer the test marks, declined or
left processing until the test settles them), listing a customer's payments a
page at a time, newest first, reading payments and their charges, listing a
payment's disputes, reading a dispute, and accepting one. It keeps every
request, so a test reads "one charge" and "nothing written" from it. Anything
else is answered 404 "Not modelled", and kept too. A test can hold a charge's
answer, a read or a customer's payment list, to force an order, and date
payments in the past.

`RefundNotices` records what the refunds team is sent instead."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from pydantic import BaseModel

from backend.data.notifications import NotificationResult

# `stripe_client.api_base_override` honours an API base only beside a test key.
STRIPE_KEY = "sk_test_paid_top_ups"  # pragma: allowlist secret
# The longest a held read waits for the test to let it go.
HELD_SECONDS = 60.0


class StripeRequest(BaseModel):
    method: str
    path: str
    fields: dict[str, str]


class FakeStripe:
    """Stripe's API as a paid top-up, the reconciliation job and the
    dispute and refund webhooks call it."""

    def __init__(self) -> None:
        self.requests: list[StripeRequest] = []
        # The payments the platform's charges made, as (customer, payment id).
        self._charged: list[tuple[str, str]] = []
        self._payments: dict[str, dict[str, Any]] = {}
        self._charges: dict[str, dict[str, Any]] = {}
        self._disputes: dict[str, dict[str, Any]] = {}
        self._declining: set[str] = set()
        self._processing: set[str] = set()
        self._cardless: set[str] = set()
        self._lock = threading.Lock()
        # The kinds of read held until `release`: "charge", "dispute".
        self._holding: set[str] = set()
        # Customers whose payment lists are held until `release`: every page,
        # or only the pages after the first.
        self._held_lists: set[str] = set()
        self._held_later_pages: set[str] = set()
        # Disputes whose reads are held until `release`: by id, how many more
        # of its reads to hold (None: every one).
        self._held_disputes: dict[str, int | None] = {}
        self._held = threading.Event()
        self._released = threading.Event()
        # Disputes that move on after some reads: id -> [reads left, status].
        self._moves: dict[str, list[Any]] = {}
        # Charges whose answers are held, each until `release_charge`.
        self._holding_charges = False
        self._charge_gates: dict[str, threading.Event] = {}
        self._gates_changed = threading.Condition()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def open(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._released.set()
        with self._gates_changed:
            for gate in self._charge_gates.values():
                gate.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=10)

    # ---- What the test sets up or does at Stripe's end ---- #

    def decline(self, customer: str) -> None:
        """Decline every charge of *customer*'s card from now on."""
        with self._lock:
            self._declining.add(customer)

    def stop_declining(self, customer: str) -> None:
        """Charge *customer*'s card again, as once they replaced it."""
        with self._lock:
            self._declining.discard(customer)

    def leave_processing(self, customer: str) -> None:
        """Answer every charge of *customer*'s card as still processing, until
        the test settles it (`settle`)."""
        with self._lock:
            self._processing.add(customer)

    def settle(self, payment_id: str) -> None:
        """A payment left processing goes through, with a charge to read."""
        with self._lock:
            payment = self._payments[payment_id]
            charge_id = f"ch_{uuid4().hex[:24]}"
            self._charges[charge_id] = _charge_of(charge_id, payment)
            payment.update(status="succeeded", latest_charge=charge_id)

    def remove_card(self, customer: str) -> None:
        """*customer* has no card any more."""
        with self._lock:
            self._cardless.add(customer)

    def add_declined_payments(
        self, customer: str, amount: int, tags: list[dict[str, str]], created: int
    ) -> None:
        """A charge of *customer*'s card made at *created* (Unix seconds) and
        declined for each of *tags*, its metadata: as a dead card's automatic
        top-ups leave them."""
        with self._lock:
            for metadata in tags:
                payment = self._new_payment(
                    customer, amount, metadata, "requires_payment_method"
                )
                payment["created"] = created

    def date_payments(self, payment_ids: list[str], created: int) -> None:
        """Move *payment_ids* to *created* (Unix seconds), as made then."""
        with self._lock:
            for payment_id in payment_ids:
                self._payments[payment_id]["created"] = created

    def refund(self, payment_id: str, cents: int) -> str:
        """Refund *cents* of a payment's charge, as the Dashboard does."""
        with self._lock:
            charge = self._charges[self._payments[payment_id]["latest_charge"]]
            charge["amount_refunded"] += cents
            charge["refunded"] = charge["amount_refunded"] >= charge["amount"]
        return f"re_{uuid4().hex[:24]}"

    def dispute(
        self,
        payment_id: str,
        status: str = "needs_response",
        amount: int | None = None,
        listed: bool = True,
    ) -> str:
        """Dispute a payment's charge, as the cardholder's bank does: the
        charge reads disputed, and the dispute is listed for the payment
        unless *listed* is false."""
        dispute_id = f"dp_{uuid4().hex[:24]}"
        with self._lock:
            payment = self._payments[payment_id]
            charge = self._charges[payment["latest_charge"]]
            charge["disputed"] = True
            if listed:
                self._disputes[dispute_id] = {
                    "id": dispute_id,
                    "object": "dispute",
                    "amount": payment["amount"] if amount is None else amount,
                    "currency": "usd",
                    "status": status,
                    "reason": "product_not_received",
                    "payment_intent": payment_id,
                    "charge": charge["id"],
                    "livemode": False,
                }
        return dispute_id

    def set_dispute_status(self, dispute_id: str, status: str) -> None:
        """Move a dispute on, as its bank or a person answering it in Stripe
        does."""
        with self._lock:
            self._disputes[dispute_id]["status"] = status

    def dispute_moves_after(self, dispute_id: str, reads: int, status: str) -> None:
        """Move a dispute on to *status* once it has been read *reads* times:
        its bank deciding between two of the platform's reads."""
        with self._lock:
            self._moves[dispute_id] = [reads, status]

    def name_another_payer(self, payment_id: str, user_id: str) -> None:
        """Make a payment's metadata name *user_id* as its payer."""
        with self._lock:
            self._payments[payment_id]["metadata"]["user_id"] = user_id

    def add_payment(
        self,
        customer: str,
        amount: int,
        metadata: dict[str, str],
        currency: str = "usd",
        charged: bool = True,
    ) -> str:
        """A payment that succeeded without going through the platform, in
        *currency*, with a charge to read unless not *charged*."""
        with self._lock:
            payment = self._new_payment(
                customer, amount, metadata, "succeeded", currency, charged
            )
            return payment["id"]

    def hold_charge_reads(self) -> None:
        """Answer each charge read only once `release` is called, with the
        charge as it was when the read came in."""
        with self._lock:
            self._holding.add("charge")

    def hold_dispute_reads(
        self, dispute_id: str | None = None, times: int | None = None
    ) -> None:
        """Answer each read of *dispute_id*, or of every dispute, only once
        `release` is called, with the dispute as it was when the read came in;
        given *times*, only that many of its next reads."""
        with self._lock:
            if dispute_id is None:
                self._holding.add("dispute")
            else:
                self._held_disputes[dispute_id] = times

    def hold_payment_lists(self, customer: str) -> None:
        """Answer each list of *customer*'s payments only once `release` is
        called, with the payments as they were when the list was asked for."""
        with self._lock:
            self._held_lists.add(customer)

    def hold_later_pages(self, customer: str) -> None:
        """Answer each page of *customer*'s payments after the first only once
        `release` is called."""
        with self._lock:
            self._held_later_pages.add(customer)

    def wait_until_a_read_is_held(self, timeout: float = HELD_SECONDS) -> bool:
        return self._held.wait(timeout)

    def release(self) -> None:
        self._released.set()

    def hold_charges(self) -> None:
        """Make each charge, then hold its answer until `release_charge`."""
        with self._lock:
            self._holding_charges = True

    def wait_until_charges_held(
        self, count: int, timeout: float = HELD_SECONDS
    ) -> bool:
        with self._gates_changed:
            return self._gates_changed.wait_for(
                lambda: len(self._charge_gates) >= count, timeout
            )

    def release_charge(self, payment_id: str) -> None:
        with self._gates_changed:
            gate = self._charge_gates.get(payment_id)
        if gate is not None:
            gate.set()

    # ---- What the test reads ---- #

    def charges(self, customer: str) -> list[StripeRequest]:
        """Every charge *customer*'s card was asked for."""
        with self._lock:
            return [
                r
                for r in self.requests
                if r.method == "POST"
                and r.path == "/v1/payment_intents"
                and r.fields.get("customer") == customer
            ]

    def pages_listed(self, customer: str) -> list[str]:
        """Each page of *customer*'s payments asked for: "first", or "next"
        for one after a page."""
        with self._lock:
            return [
                "next" if "starting_after" in r.fields else "first"
                for r in self.requests
                if r.method == "GET"
                and r.path == "/v1/payment_intents"
                and r.fields.get("customer") == customer
            ]

    def payments_charged(self, customer: str) -> list[str]:
        """The payments *customer*'s charges made, declined ones included."""
        with self._lock:
            return [p for c, p in self._charged if c == customer]

    def mark(self) -> int:
        with self._lock:
            return len(self.requests)

    def writes_since(self, mark: int) -> list[StripeRequest]:
        with self._lock:
            return [r for r in self.requests[mark:] if r.method != "GET"]

    # ---- The API ---- #

    def answer(self, method: str, path: str, fields: dict[str, str]) -> tuple[int, Any]:
        with self._lock:
            self.requests.append(StripeRequest(method=method, path=path, fields=fields))
        parts = path.strip("/").split("/")
        if method == "GET" and path == "/v1/payment_methods":
            customer = fields["customer"]
            with self._lock:
                cards = [] if customer in self._cardless else [_card(customer)]
            return 200, _listed("/v1/payment_methods", cards)
        if method == "POST" and path == "/v1/payment_intents":
            return self._charge(fields)
        if method == "GET" and path == "/v1/payment_intents":
            return 200, self._list_payments(fields)
        if (
            method == "GET"
            and parts[:2] == ["v1", "payment_intents"]
            and len(parts) == 3
        ):
            return self._read(self._payments, parts[2])
        if method == "GET" and parts[:2] == ["v1", "charges"] and len(parts) == 3:
            return self._read_held("charge", self._charges, parts[2])
        if method == "GET" and path == "/v1/disputes":
            return 200, self._list_disputes(fields)
        if method == "GET" and parts[:2] == ["v1", "disputes"] and len(parts) == 3:
            return self._read_held("dispute", self._disputes, parts[2])
        if (
            method == "POST"
            and parts[:2] == ["v1", "disputes"]
            and parts[3:] == ["close"]
        ):
            return 200, self._close_dispute(parts[2])
        return 404, _error("invalid_request_error", f"Not modelled: {method} {path}")

    def _list_disputes(self, fields: dict[str, str]) -> dict[str, Any]:
        with self._lock:
            listed = [
                dict(d)
                for d in self._disputes.values()
                if d["payment_intent"] == fields.get("payment_intent")
            ]
        return _listed("/v1/disputes", listed)

    def _close_dispute(self, dispute_id: str) -> dict[str, Any]:
        """Accepting a dispute: a chargeback is lost, an inquiry closed."""
        with self._lock:
            dispute = self._disputes.get(dispute_id)
            if dispute is None:
                return {"id": dispute_id, "object": "dispute", "status": "lost"}
            dispute["status"] = (
                "warning_closed" if dispute["status"].startswith("warning_") else "lost"
            )
            return dict(dispute)

    def _charge(self, fields: dict[str, str]) -> tuple[int, Any]:
        customer = fields["customer"]
        metadata = {
            key[len("metadata[") : -1]: value
            for key, value in fields.items()
            if key.startswith("metadata[")
        }
        with self._lock:
            declined = customer in self._declining
            status = "requires_payment_method" if declined else "succeeded"
            if customer in self._processing:
                status = "processing"
            payment = self._new_payment(
                customer, int(fields["amount"]), metadata, status
            )
            self._charged.append((customer, payment["id"]))
            holding = self._holding_charges
        if holding:
            gate = threading.Event()
            with self._gates_changed:
                self._charge_gates[payment["id"]] = gate
                self._gates_changed.notify_all()
            gate.wait(HELD_SECONDS)
        if declined:
            error = _error("card_error", "Your card has insufficient funds.")
            error["error"].update(
                code="card_declined",
                decline_code="insufficient_funds",
                payment_intent=payment,
            )
            return 402, error
        return 200, payment

    def _new_payment(
        self,
        customer: str,
        amount: int,
        metadata: dict[str, str],
        status: str,
        currency: str = "usd",
        charged: bool = True,
    ) -> dict[str, Any]:
        payment_id = f"pi_{uuid4().hex[:24]}"
        charge_id = (
            f"ch_{uuid4().hex[:24]}" if status == "succeeded" and charged else None
        )
        if charge_id:
            self._charges[charge_id] = _charge_of(
                charge_id, {"id": payment_id, "amount": amount}
            )
        self._payments[payment_id] = {
            "id": payment_id,
            "object": "payment_intent",
            "status": status,
            "amount": amount,
            "currency": currency,
            "customer": customer,
            "description": "AutoGPT Platform Credits",
            "metadata": metadata,
            "latest_charge": charge_id,
            "invoice": None,
            "created": int(time.time()),
            "livemode": False,
        }
        return self._payments[payment_id]

    def _list_payments(self, fields: dict[str, str]) -> dict[str, Any]:
        """A page of a customer's payments, newest first, as Stripe pages
        them: at most `limit`, after the one `starting_after` names."""
        since = int(fields.get("created[gte]", "0"))
        with self._lock:
            listed = sorted(
                (
                    json.loads(json.dumps(p))
                    for p in reversed(self._payments.values())
                    if p["customer"] == fields.get("customer") and p["created"] >= since
                ),
                key=lambda p: p["created"],
                reverse=True,
            )
            customer = fields.get("customer")
            holding = customer in self._held_lists or (
                customer in self._held_later_pages and "starting_after" in fields
            )
        after = fields.get("starting_after")
        if after:
            listed = listed[[p["id"] for p in listed].index(after) + 1 :]
        limit = int(fields.get("limit", "10"))
        if holding:
            self._held.set()
            self._released.wait(HELD_SECONDS)
        page = _listed("/v1/payment_intents", listed[:limit])
        page["has_more"] = len(listed) > limit
        return page

    def _read(self, store: dict[str, dict[str, Any]], key: str) -> tuple[int, Any]:
        with self._lock:
            found = store.get(key)
            answer = json.loads(json.dumps(found)) if found else None
        if answer is None:
            return 404, _error("invalid_request_error", f"No such object: {key}")
        return 200, answer

    def _read_held(
        self, kind: str, store: dict[str, dict[str, Any]], key: str
    ) -> tuple[int, Any]:
        """A read the test may hold: answered as the object was when it came
        in, once `release` is called. A dispute set to move on does so once
        it has been read enough times."""
        status, found = self._read(store, key)
        with self._lock:
            holding = kind in self._holding
            left = self._held_disputes.get(key, 0) if kind == "dispute" else 0
            if left is None or left > 0:
                holding = True
                if left is not None:
                    self._held_disputes[key] = left - 1
            move = self._moves.get(key) if kind == "dispute" else None
            if move is not None:
                move[0] -= 1
                if move[0] <= 0:
                    self._disputes[key]["status"] = move[1]
                    del self._moves[key]
        if holding:
            self._held.set()
            self._released.wait(HELD_SECONDS)
        return status, found


class RefundNotices:
    """The notices the refunds team is sent, as (kind, refund or dispute id),
    recorded where the platform queues them. A refused send is answered as
    the queue answers one it can't publish, a result that says so, and
    records nothing."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self._refusing = False

    def refuse_next(self) -> None:
        self._refusing = True

    async def queue(self, event: Any) -> NotificationResult:
        if self._refusing:
            self._refusing = False
            return NotificationResult(
                success=False, message="The notification queue refused the notice"
            )
        self.sent.append((event.data.kind, event.data.refund_request_id))
        return NotificationResult(success=True, message="Queued")


def _charge_of(charge_id: str, payment: dict[str, Any]) -> dict[str, Any]:
    """A payment's charge, as made when the payment went through."""
    return {
        "id": charge_id,
        "object": "charge",
        "amount": payment["amount"],
        "amount_refunded": 0,
        "refunded": False,
        "disputed": False,
        "payment_intent": payment["id"],
        "livemode": False,
    }


def _card(customer: str) -> dict[str, Any]:
    return {
        "id": f"pm_card_{customer}",
        "object": "payment_method",
        "type": "card",
        "customer": customer,
        "card": {"brand": "visa", "last4": "4242", "exp_month": 12, "exp_year": 2040},
        "livemode": False,
    }


def _listed(url: str, data: list[dict[str, Any]]) -> dict[str, Any]:
    return {"object": "list", "url": url, "has_more": False, "data": data}


def _error(kind: str, message: str) -> dict[str, Any]:
    return {"error": {"type": kind, "message": message}}


def _handler(fake: FakeStripe) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlparse(self.path)
            self._send(*fake.answer("GET", url.path, _fields(url.query)))

        def do_POST(self) -> None:
            url = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length).decode()
            self._send(*fake.answer("POST", url.path, _fields(body)))

        def _send(self, status: int, body: Any) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            """Quiet: the test reads the requests, not a request log."""

    return Handler


def _fields(encoded: str) -> dict[str, str]:
    return {key: values[0] for key, values in parse_qs(encoded).items()}
