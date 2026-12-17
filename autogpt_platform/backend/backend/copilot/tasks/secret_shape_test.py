"""What the keeper's packet withholds as a secret and what it lets through
(``secret_shape.py``, read through ``packet.clean_text``): a card number is
withheld where it stands and the rest of the message goes in; a value given
for a secret's name is withheld however it is phrased; ordinary lists of
dates, prices, times, phone numbers and addresses go in whole."""

import random
from collections.abc import Callable

import pytest

from backend.copilot.tasks.packet_text import clean_text

SAMPLES = 300
MAX_CHARS = 600


def _sent(text: str) -> str:
    """*text* as the packet sends it when nothing in it is withheld."""
    return " ".join(text.split())


def _date(r: random.Random) -> str:
    return f"2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"


def _phone(r: random.Random) -> str:
    area, exchange, line = r.randint(200, 999), r.randint(200, 999), r.randint(0, 9999)
    layout = r.choice(
        [
            "{a} {b} {c:04d}",
            "{a}-{b}-{c:04d}",
            "({a}) {b}-{c:04d}",
            "{a}.{b}.{c:04d}",
            "+1 {a} {b} {c:04d}",
            "{a}{b}{c:04d}",
            "{b}-{c:04d}",
        ]
    )
    return layout.format(a=area, b=exchange, c=line)


def _price(r: random.Random) -> str:
    return f"{r.randint(1, 999)}.{r.randint(0, 99):02d}"


def _time(r: random.Random) -> str:
    return f"{r.randint(7, 18)}.{r.choice(['00', '15', '30', '45'])}"


def _address(r: random.Random) -> str:
    return ".".join(str(r.randint(0, 255)) for _ in range(4))


def _lines(ask: str, make: Callable[[random.Random], str], count: int, mark: str = ""):
    def build(r: random.Random) -> str:
        return "\n".join([ask, *(mark + make(r) for _ in range(count))])

    return build


def _on_a_line(ask: str, make: Callable[[random.Random], str], count: int):
    def build(r: random.Random) -> str:
        return " ".join([ask, *(make(r) for _ in range(count))])

    return build


# The list shapes a review measured withheld whole, 50% to 84% of the time.
LISTS: dict[str, Callable[[random.Random], str]] = {
    "4 dates one per line": _lines("Can you do any of these?", _date, 4),
    "3 phone numbers one per line": _lines("Call one of these:", _phone, 3),
    "6 prices on a line": _on_a_line("Prices:", _price, 6),
    "4 bulleted prices": _lines("Totals:", _price, 4, mark="- "),
    "5 times one per line": _lines("I'm free at:", _time, 5),
    "2 IP addresses one per line": _lines("Allow these:", _address, 2),
}


@pytest.mark.parametrize("shape", list(LISTS))
def test_a_list_of_numbers_goes_in_whole(shape):
    r = random.Random(shape)
    said = [LISTS[shape](r) for _ in range(SAMPLES)]

    changed = [text for text in said if clean_text(text, MAX_CHARS) != _sent(text)]

    assert changed == []


@pytest.mark.parametrize(
    "said",
    [
        "Can you do any of these?\n2026-12-08\n2026-12-10\n2026-12-15",
        "Prices: 12.50 13.75 9.99 20.00 14.25 7.10",
        "Invoice 2026-12-04 for order 1234 5678",
        "Order 4242 4242 4242 4241 shipped",
    ],
)
def test_numbers_that_are_no_card_go_in_whole(said):
    assert clean_text(said, MAX_CHARS) == _sent(said)


# Published test card numbers, in the layouts their brands print.
CARDS = [
    "4242 4242 4242 4242",
    "5555 5555 5555 4444",
    "3782 822463 10005",
    "3056 930902 5904",
    "6205 5000 0000 0000 004",
    "4242424242424242",
]


@pytest.mark.parametrize("card", CARDS)
def test_only_the_card_number_is_withheld(card):
    said = f"Pay 2026-12-08 with card {card} exp 12/29, 3 nights"

    text = clean_text(said, MAX_CHARS)

    assert text == "Pay 2026-12-08 with card [withheld] exp 12/29, 3 nights"


SEPARATORS = {
    "a space": " ",
    "a tab": "\t",
    "two spaces": "  ",
    "a line break": "\n",
    "a dot": ".",
    "a hyphen": "-",
    "a spaced hyphen": " - ",
    "an en dash": "\u2013",
    "a non-breaking hyphen": "\u2011",
    "a minus sign": "\u2212",
    "a slash": "/",
    "an underscore": "_",
    "a comma": ",",
    "a fullwidth hyphen": "\uff0d",
    "a middle dot": "\u00b7",
    "a comma and a space": ", ",
}


@pytest.mark.parametrize("split_by", list(SEPARATORS))
def test_a_card_split_by_any_one_separator_is_withheld(split_by):
    card = SEPARATORS[split_by].join(["4242"] * 4)

    text = clean_text(f"card no. {card} exp 12/29", MAX_CHARS)

    assert text == "card no. [withheld] exp 12/29"


@pytest.mark.parametrize(
    "said, value",
    [
        ("my PIN number is 1234", "1234"),
        ("PIN number: 1234", "1234"),
        ("PIN code 1234", "1234"),
        ("PIN is: 1234", "1234"),
        ("PIN no. 1234", "1234"),
        ("PIN # 1234", "1234"),
        ("CVV is: 123", "123"),
        ("cvv code 123", "123"),
        ("CVV number 123", "123"),
        ("CVC code: 123", "123"),
        ("pass code 482193", "482193"),
        ("pass word: Tr0ub4dor&3", "Tr0ub4dor"),
        ("password - Tr0ub4dor&3", "Tr0ub4dor"),
        ("password \u2013 Tr0ub4dor&3", "Tr0ub4dor"),
        ("password is: Tr0ub4dor&3", "Tr0ub4dor"),
        ("my PIN number\n1234", "1234"),
        ("Password:\n- Tr0ub4dor&3", "Tr0ub4dor"),
        # Fullwidth colons, as CJK input methods type them.
        ("PIN\uff1a1234", "1234"),
        ("CVV\uff1a123", "123"),
        ("password\uff1a4EBtDyQXk", "4EBtDyQXk"),
        ("PIN-1234", "1234"),
        ("PIN\u201326244", "26244"),
        ("PIN: '1234'", "1234"),
        ("CVV (706)", "706"),
        ("PIN was 17223", "17223"),
        ("password was 4EBtDyQXk", "4EBtDyQXk"),
        ("password's 4EBtDyQXk", "4EBtDyQXk"),
        ("password -> 4EBtDyQXk", "4EBtDyQXk"),
        ("CSC 132", "132"),
        ("sec code 197", "197"),
        ("OTP: 650627", "650627"),
        ("one-time code 178122", "178122"),
        ("2FA code 126400", "126400"),
        ("access code 697076", "697076"),
        ("door code 353261", "353261"),
        ("login code 33909", "33909"),
        ("PIN: 7 9 2 2", "7 9 2 2"),
        ("the password for the wifi is 4EBtDyQXk", "4EBtDyQXk"),
        ("creds: jo:4EBtDyQXk", "4EBtDyQXk"),
        # A PIN's name with a word for it, in any case: a review found these
        # sent while "my pin 4821" was withheld.
        ("my pin number 4821", "4821"),
        ("Pin code 4821", "4821"),
        ("pin no. 4821", "4821"),
        ("Pin No 4821", "4821"),
        ("pin # 4821", "4821"),
        ("pin#4821", "4821"),
        # A short code given with what it is for.
        ("the PIN for my card is 4821", "4821"),
        ("PIN for my debit card: 4821", "4821"),
        ("the CVV on the back is 123", "123"),
        ("cvv of the card: 123", "123"),
        ("passcode for the alarm: 4821", "4821"),
        ("the pass code for the gate is 4821", "4821"),
        ("the OTP for the bank is 4821", "4821"),
        # A plain word given for a password; a key in the forms it is sent.
        ("the password is sunshine", "sunshine"),
        ("Password: sunshine", "sunshine"),
        ("pass: Tr0ub4dor&3", "Tr0ub4dor"),
        ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("Bearer abc123def456ghi789", "abc123def456ghi789"),
        ("api key: 9f8e7d6c5b4a3f2e", "9f8e7d6c5b4a3f2e"),
        ("hook https://hooks.example.com/T0A1B2/Zx9Yw8Vu7Ts6Rq5Po4Nm3", "Zx9Yw8Vu"),
        ("PIN: 123456789", "123456789"),
    ],
)
def test_a_value_given_for_a_secret_s_name_is_withheld_however_phrased(said, value):
    text = clean_text(f"Here: {said} thanks", MAX_CHARS)

    assert value not in text


@pytest.mark.parametrize(
    "said",
    [
        "PIN the post to the top",
        "the code is in PR 4521",
        "pass the salt",
        "version 1.2.3",
        "call 555-0100",
        "Pass code reviews to Sam by 2026-12-08",
        "the pin is in the drawer",
        "Things to change:\n- password\n- username",
        "Reset the password\n- open the settings first",
        # Notes and agendas about a secret, not the secret.
        "API key - rotate it monthly",
        "Fields: username - required, password - required",
        "token - refresh flow is broken",
        "access token - expires hourly",
        "Remind me: password - change it on Monday",
        "Secret - Garden party on Friday",
        "Your PIN code is required at checkout",
        "the PIN number is printed on the letter",
        "pin code 90210 area",
        "pin number 12345 on the board",
        "the password for the account is required",
        # Names a review found withheld in notes: a credential's state, a year
        # or a status code after a code's name, a number on the next line.
        "The credential is invalid, please reconnect Gmail",
        "Your credential is missing for Notion",
        "The GitHub credential is expired since 2026-12-01",
        "The password is incorrect",
        "OTP 2026 rollout plan",
        "Auth code 401 returned by the API",
        "Notes: change the door code\n4821 tickets sold",
        "Todo:\n- update password\n- 2026-12-08 deploy",
        "update password 2026-12-08 deploy",
        "Your boarding pass ABC12345 is attached",
        "pass 2026-12-08 to finance",
        # Prose a review of the docs found withheld: a word after "basic" or
        # "bearer", a link or a file name, a plain word after a key's name or
        # "pass", a PIN or a CVC said to be something, a password's state.
        "## Basic Structure",
        "Use the basic features first",
        "All routes require bearer authentication",
        "See https://github.com/Significant-Gravitas/AutoGPT/pull/13359 for it",
        "Join https://discord.com/channels/1092243196446249134/1095817829405704305",
        "It writes 2010_nobel_prize_winners.txt",
        "Read block-integrations/dataforb2b/enrich.md first",
        "* [Improved credential matching](https://example.com/pull/11908) so",
        "Search sits behind the Firecrawl API key: people and company search",
        "Token: rotated weekly by the platform team",
        "Lint excluding the type pass: passed",
        "Keep the card number and CVC is acceptable here",
        "Error output pin is already defined on the block",
        "The password is already set in the vault",
        "The password is updated in the vault",
    ],
)
def test_ordinary_prose_goes_in_whole(said):
    assert clean_text(said, MAX_CHARS) == _sent(said)
