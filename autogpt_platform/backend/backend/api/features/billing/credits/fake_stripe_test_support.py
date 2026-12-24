"""Stripe over HTTP on localhost, for tests of what a customer's card pays.

It has a ledger of its own. A charge takes the money the moment the request
comes in, as at Stripe, so what a customer paid is read from here and not from
anything the platform says. It keeps Stripe's idempotency rules: a repeated key
gets the first answer back, and is refused with other parameters. A test can
hold a charge's answer, or lose it on the way back.

It also signs session tokens and serves the key set that checks them. It knows
nothing of how the platform keeps a customer from paying twice."""

import asyncio
import json
import socket
import threading
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from pydantic import BaseModel

# A cap against a hang, never a wait a passing test sits through.
HANG_SECONDS = 120.0


class Charge(BaseModel):
    payment: str
    cents: int


class FakeStripe:
    def __init__(self) -> None:
        self._key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self._customers: dict[str, str] = {}
        self._payments: dict[str, dict[str, Any]] = {}
        self._first_answers: dict[str, tuple[str, int, Any]] = {}
        self._new_cards: dict[str, str] = {}
        self._declining: set[str] = set()
        self._declining_next: set[str] = set()
        self._losing_answers: set[str] = set()
        self._holding: set[str] = set()
        self._charging_late: set[str] = set()
        self._dropping: set[str] = set()
        self._refusing: dict[str, tuple[int, Any]] = {}
        self._refusing_repeats: set[str] = set()
        self._failing_after: set[str] = set()
        self._stalling: set[str] = set()
        self._in_progress: set[str] = set()
        self._hanging_up: set[str] = set()
        self._asked: Counter[str] = Counter()
        self._lists_asked: Counter[str] = Counter()
        self._changed = threading.Condition()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def open(self) -> None:
        self._thread.start()

    def close(self) -> None:
        with self._changed:
            self._holding.clear()
            self._charging_late.clear()
            self._stalling.clear()
            self._changed.notify_all()
        self._server.shutdown()
        self._server.server_close()

    # ---- What a test does at Stripe's end ---- #

    def hold_charges(self, user_id: str) -> None:
        """Take the money, and answer only once `release_charges` is called."""
        with self._changed:
            self._holding.add(user_id)

    def release_charges(self, user_id: str) -> None:
        with self._changed:
            self._holding.discard(user_id)
            self._changed.notify_all()

    def charge_late(self, user_id: str) -> None:
        """Take the money only once `stop_charging_late` is called, whether or
        not whoever asked is still waiting. A card added since isn't held up."""
        with self._changed:
            self._charging_late.add(user_id)

    def hang_up_on_the_next(self, user_id: str) -> None:
        """Drop the connection as a charge comes in, and work on it all the
        same: whoever asked is left not knowing. For use with `charge_late`."""
        with self._changed:
            self._hanging_up.add(user_id)

    def drop_late_charges(self, user_id: str) -> None:
        """The charges held up by `charge_late` come to nothing: no money is
        taken, and nobody hears of it."""
        with self._changed:
            self._dropping.add(user_id)
            self._charging_late.discard(user_id)
            self._changed.notify_all()

    def stop_charging_late(self, user_id: str) -> None:
        with self._changed:
            self._charging_late.discard(user_id)
            self._changed.notify_all()

    def stall_lists(self, user_id: str) -> None:
        """Answer what this person paid only once `stop_stalling` is called."""
        with self._changed:
            self._stalling.add(user_id)

    def stop_stalling(self, user_id: str) -> None:
        with self._changed:
            self._stalling.discard(user_id)
            self._changed.notify_all()

    def refuse_the_next(self, user_id: str, status: int, kind: str) -> None:
        """Turn one charge away with *status*, and take no money for it."""
        with self._changed:
            self._refusing[user_id] = status, _error(kind, "Refused")

    def refuse_repeats(self, user_id: str) -> None:
        """Too many requests, for any charge sent again under the same key."""
        with self._changed:
            self._refusing_repeats.add(user_id)

    def fail_after_the_next(self, user_id: str) -> None:
        """Take the money for one charge, and answer with a fault of ours."""
        with self._changed:
            self._failing_after.add(user_id)

    def lose_answers(self, user_id: str) -> None:
        """Take the money, and drop the connection before answering."""
        with self._changed:
            self._losing_answers.add(user_id)

    def stop_losing_answers(self, user_id: str) -> None:
        with self._changed:
            self._losing_answers.discard(user_id)

    def decline(self, user_id: str) -> None:
        with self._changed:
            self._declining.add(user_id)

    def decline_the_next(self, user_id: str) -> None:
        """One charge, and take the ones after it."""
        with self._changed:
            self._declining_next.add(user_id)

    def stop_declining(self, user_id: str) -> None:
        with self._changed:
            self._declining.discard(user_id)

    def add_card(self, user_id: str) -> None:
        """A new card, listed before the one they had, as Stripe lists them."""
        with self._changed:
            self._new_cards[user_id] = f"pm_{uuid4().hex[:24]}"

    # ---- What a test reads ---- #

    def paid(self, user_id: str) -> list[Charge]:
        """Every payment Stripe took from this person, oldest first."""
        with self._changed:
            return self._paid(user_id)

    async def until_paid(self, user_id: str, count: int) -> None:
        def wait() -> bool:
            with self._changed:
                return self._changed.wait_for(
                    lambda: len(self._paid(user_id)) >= count, HANG_SECONDS
                )

        assert await asyncio.to_thread(wait), f"Stripe never saw charge {count}"

    def charges_asked(self, user_id: str) -> int:
        """How often a charge of this person's card was asked for."""
        with self._changed:
            return self._asked[user_id]

    def lists_asked(self, user_id: str) -> int:
        """How often Stripe was asked what this person paid."""
        with self._changed:
            return self._lists_asked[user_id]

    async def until_asked(self, user_id: str) -> None:
        """Until a charge of this person's card was asked for."""

        def wait() -> bool:
            with self._changed:
                return self._changed.wait_for(
                    lambda: user_id in self._asked, HANG_SECONDS
                )

        assert await asyncio.to_thread(wait), "Stripe was never asked for a charge"

    def sign(self, claims: dict[str, Any]) -> str:
        return jwt.encode(claims, self._key, algorithm="RS256", headers={"kid": "k"})

    # ---- The API ---- #

    def answer(
        self, method: str, path: str, fields: dict[str, str], key: str | None
    ) -> tuple[int, Any] | None:
        """A status and body, or None for an answer lost on the way."""
        if path == "/jwks":
            public = RSAAlgorithm.to_jwk(self._key.public_key())
            return 200, {
                "keys": [
                    {**json.loads(public), "kid": "k", "alg": "RS256", "use": "sig"}
                ]
            }
        request = json.dumps([method, path, fields], sort_keys=True)
        if method == "POST" and key:
            with self._changed:
                first = self._first_answers.get(key)
                if key in self._in_progress:
                    error = _error("idempotency_error", "Key in use")
                    error["error"]["code"] = "idempotency_key_in_use"
                    return 409, error
            if first is not None:
                if first[0] != request:
                    return 400, _error("idempotency_error", "Key reused differently")
                user_id = self._user_of(fields)
                if user_id in self._refusing_repeats:
                    return 429, _error("invalid_request_error", "Too many requests")
                if path == "/v1/payment_intents" and user_id in self._losing_answers:
                    return None
                return first[1], first[2]
        if path == "/v1/payment_intents" and method == "POST":
            if self._hangs_up(self._user_of(fields)):
                work = threading.Thread(
                    target=self._charge, args=(request, fields, key), daemon=True
                )
                work.start()
                return None
            return self._charge(request, fields, key)
        status, body = self._other(method, path, fields)
        if method == "POST" and key:
            with self._changed:
                self._first_answers[key] = (request, status, body)
        return status, body

    def _charge(
        self, request: str, fields: dict[str, str], key: str | None
    ) -> tuple[int, Any] | None:
        user_id = self._user_of(fields)
        with self._changed:
            self._asked[user_id] += 1
            self._changed.notify_all()
            if user_id in self._refusing:
                return self._refusing.pop(user_id)
            newest = self._new_cards.get(user_id)
            late = newest is None or fields.get("payment_method") != newest
            if user_id in self._charging_late and late:
                self._in_progress.add(key or "")
                self._changed.wait_for(
                    lambda: user_id not in self._charging_late, HANG_SECONDS
                )
                self._in_progress.discard(key or "")
                if user_id in self._dropping:
                    return None
            declined = user_id in self._declining | self._declining_next
            self._declining_next.discard(user_id)
            if declined:
                error = _error("card_error", "Your card was declined.")
                error["error"]["code"] = "card_declined"
                return 402, error
            payment = {
                "id": f"pi_{uuid4().hex[:24]}",
                "object": "payment_intent",
                "status": "succeeded",
                "amount": int(fields["amount"]),
                "currency": fields.get("currency", "usd"),
                "customer": fields["customer"],
                "payment_method": fields.get("payment_method"),
                "latest_charge": f"ch_{uuid4().hex[:24]}",
                "metadata": _nested(fields, "metadata"),
                "created": int(time.time()),
                "invoice": None,
                "livemode": False,
            }
            self._payments[payment["id"]] = payment
            if key:
                self._first_answers[key] = (request, 200, payment)
            self._changed.notify_all()
            self._changed.wait_for(lambda: user_id not in self._holding, HANG_SECONDS)
            if user_id in self._losing_answers:
                return None
            if user_id in self._failing_after:
                self._failing_after.discard(user_id)
                return 500, _error("api_error", "Something went wrong")
        return 200, payment

    def _other(self, method: str, path: str, fields: dict[str, str]) -> tuple[int, Any]:
        if method == "POST" and path == "/v1/customers":
            user_id = fields["metadata[user_id]"]
            with self._changed:
                customer = f"cus_{uuid4().hex[:14]}"
                self._customers[customer] = user_id
            return 200, {"id": customer, "object": "customer", "livemode": False}
        if method == "POST" and path == "/v1/setup_intents":
            return 200, {
                "id": f"seti_{uuid4().hex[:24]}",
                "object": "setup_intent",
                "status": "succeeded",
            }
        if path == "/v1/payment_methods":
            customer = fields["customer"]
            cards = [_card(customer, f"pm_{customer}")]
            with self._changed:
                newer = self._new_cards.get(self._user_of(fields))
            if newer:
                cards.insert(0, _card(customer, newer))
            return 200, _listed(path, cards)
        if path == "/v1/payment_intents":
            since = int(fields.get("created[gte]", "0"))
            user_id = self._user_of(fields)
            with self._changed:
                self._lists_asked[user_id] += 1
                self._changed.wait_for(
                    lambda: user_id not in self._stalling, HANG_SECONDS
                )
                mine = [
                    p
                    for p in reversed(self._payments.values())
                    if p["customer"] == fields.get("customer") and p["created"] >= since
                ]
            return 200, _listed(path, mine)
        kind, _, object_id = path.removeprefix("/v1/").partition("/")
        if kind == "payment_intents" and object_id in self._payments:
            return 200, self._payments[object_id]
        if kind == "charges":
            return 200, {
                "id": object_id,
                "object": "charge",
                "refunded": False,
                "amount_refunded": 0,
                "disputed": False,
            }
        return 404, _error("invalid_request_error", f"Not modelled: {method} {path}")

    def _paid(self, user_id: str) -> list[Charge]:
        return [
            Charge(payment=p["id"], cents=p["amount"])
            for p in self._payments.values()
            if self._customers.get(p["customer"]) == user_id
        ]

    def _hangs_up(self, user_id: str) -> bool:
        with self._changed:
            if user_id not in self._hanging_up:
                return False
            self._hanging_up.discard(user_id)
            return True

    def _user_of(self, fields: dict[str, str]) -> str:
        return self._customers.get(fields.get("customer", ""), "")


def _handler(fake: FakeStripe) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._reply(urlparse(self.path).query)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            self._reply(self.rfile.read(length).decode())

        def _reply(self, encoded: str) -> None:
            fields = {k: v[0] for k, v in parse_qs(encoded).items()}
            answer = fake.answer(
                self.command,
                urlparse(self.path).path,
                fields,
                self.headers.get("Idempotency-Key"),
            )
            if answer is None:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            status, body = answer
            data = json.dumps(body).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                """Whoever asked is gone, such as a killed worker."""

        def log_message(self, format: str, *args: Any) -> None:
            """Quiet: a test reads the ledger, not a request log."""

    return Handler


def _nested(fields: dict[str, str], name: str) -> dict[str, str]:
    found: dict[str, str] = defaultdict(str)
    for field, value in fields.items():
        if field.startswith(f"{name}["):
            found[field[len(name) + 1 : -1]] = value
    return dict(found)


def _card(customer: str, card_id: str) -> dict[str, Any]:
    return {
        "id": card_id,
        "object": "payment_method",
        "type": "card",
        "customer": customer,
        "card": {"brand": "visa", "last4": "4242", "exp_month": 12, "exp_year": 2040},
    }


def _listed(url: str, data: list[Any]) -> dict[str, Any]:
    return {"object": "list", "url": url, "has_more": False, "data": data}


def _error(kind: str, message: str) -> dict[str, Any]:
    return {"error": {"type": kind, "message": message}}
