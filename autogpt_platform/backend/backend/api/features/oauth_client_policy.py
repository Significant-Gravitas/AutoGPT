"""Where an OAuth client may send users, and what it may call itself.

An app an admin registers has been reviewed. One that registered itself, or
describes itself in a metadata document, hasn't: it may send users to any
https site, the loopback interface or a desktop app, and its name is only a
claim. So it can't send users to this
platform's own site, and a name that claims a well-known client must be backed
by that client's own sites. An operator can also block a host or an app's link
scheme outright, which cuts off every app that sends users there.
"""

import re
import unicodedata
from collections.abc import Iterator
from typing import Optional
from urllib.parse import urlsplit

from backend.data.auth.oauth import (
    is_canonical_host,
    is_loopback_host,
    is_safe_oauth_redirect_uri,
)
from backend.util.settings import Settings

settings = Settings()

# A name that claims a well-known client may only send users to that client's
# own sites or to an app on their device; one that claims us, to no site at
# all, since a self-registered app is never ours.
_CLAIMED_NAMES: dict[str, tuple[str, tuple[str, ...]]] = {
    "autogpt": ("AutoGPT", ()),
    "otto": ("Otto", ()),
    "claude": ("Claude", ("claude.ai", "claude.com", "anthropic.com")),
    "anthropic": ("Anthropic", ("claude.ai", "claude.com", "anthropic.com")),
    "chatgpt": ("ChatGPT", ("chatgpt.com", "openai.com")),
    "openai": ("OpenAI", ("chatgpt.com", "openai.com")),
    "antigravity": ("Antigravity", ("antigravity.google", "antigravity.google.com")),
}

# Letters that read as the Latin ones those names are spelled with but that
# NFKD leaves alone, after Unicode's confusables (TR39): Cyrillic, Greek,
# Armenian, Cherokee, Lisu and Coptic letters, Latin small capitals and Latin
# letters with a stroke. Each becomes its Latin letter, in the same case.
_LOOKALIKES = str.maketrans(
    {
        lookalike: letter
        for letter, lookalikes in {
            "A": "АΑᎪꓮ",
            "a": "аαɑᴀ",
            "C": "СϹᏟꓚⲤ",
            "c": "сϲᴄⲥ",
            "D": "ᎠꓓĐ",
            "d": "ԁᴅđ",
            "E": "ЕΕᎬꓰ",
            "e": "еҽᴇ",
            "G": "ԌᏀꓖ",
            "g": "ɡɢǥց",
            "H": "НΗҺᎻꓧĦ",
            "h": "нһʜհħ",
            "I": "ІӀΙꓲǀ",
            "i": "іӏιıɩɪ",
            "L": "ᏞꓡŁ",
            "l": "ʟłƚ",
            "N": "Νꓠ",
            "n": "пηɴո",
            "O": "ОΟՕꓳⲞØ",
            "o": "оοօᴏⲟø",
            "P": "РΡᏢꓑⲢ",
            "p": "рρᴘⲣ",
            "R": "ᎡᏒꓣ",
            "r": "гʀ",
            "T": "ТΤᎢꓔŦ",
            "t": "тτᴛŧ",
            "U": "Սꓴ",
            "u": "սυᴜʋ",
            "V": "ѴᏙꓦ",
            "v": "ѵνᴠ",
            "Y": "ҮΥᎩꓬ",
            "y": "уүγʏ",
        }.items()
        for lookalike in lookalikes
    }
)
# A capital I reads as an l, and lowercasing makes it an i, so i, l, 1 and |
# all compare as l; 0 compares as o; v compares as u, since υ and ʋ read as
# either. This errs toward refusing: OpenAL reads as OpenAI too.
_ASCII_LOOKALIKES = str.maketrans("i1|0v", "lllou")
# Stands for a letter beyond ASCII the table doesn't know: ASCII's SUBSTITUTE,
# which no name holds.
_UNKNOWN = "\x1a"
_CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def redirect_problem(uri: str) -> Optional[str]:
    """Why a client that registered or described itself can't send users to
    this URI, or None if it can."""
    if not is_safe_oauth_redirect_uri(uri):
        if _misspelled_host(uri):
            return (
                "write its host as a browser does: lowercase, with no trailing "
                "dot or percent-encoding, and an IP address in its usual form"
            )
        return "use an https URL, http on localhost, or a desktop app's link"
    if redirect_host_blocked(uri):
        return "it's blocked on this server"
    parts = urlsplit(uri)
    if parts.scheme == "https" and (parts.hostname or "").lower() in _own_hosts():
        return "it's on this platform's own site"
    return None


def redirect_host_blocked(redirect_uri: str) -> bool:
    """Whether `OAUTH_BLOCKED_CLIENT_HOSTS` lists the URI's host or a domain
    it's under or, for a desktop app's link, its scheme."""
    try:
        parts = urlsplit(redirect_uri)
        host = (parts.hostname or "").lower()
    except ValueError:
        return False
    # An app's link may have no host (com.example.app:/callback): its scheme
    # names the app.
    scheme = "" if parts.scheme in ("http", "https") else parts.scheme
    for entry in settings.config.oauth_blocked_client_hosts:
        blocked = entry.strip().lower().removeprefix("*.").strip(".")
        if blocked and (on_domain(host, (blocked,)) or scheme == blocked):
            return True
    return False


def verified_callback_client(redirect_uris: list[str]) -> Optional[str]:
    """The name of the verified client (`OAUTH_VERIFIED_CALLBACK_CLIENTS`)
    whose callbacks include every one of these redirect URIs, else None, also
    for a mix of two clients' callbacks. Exact URLs, not hosts: the registrant
    picks the path and holds the PKCE verifier, so any page on the host that
    passed a code on would hand it to them."""
    if not redirect_uris:
        return None
    for name, callbacks in settings.config.oauth_verified_callback_clients.items():
        if all(uri in callbacks for uri in redirect_uris):
            return name
    return None


def unbacked_claim(name: str, redirect_uris: list[str]) -> Optional[str]:
    """The name the client claims to be, if a site it redirects to isn't that
    name's. Redirects to an app on the user's device back any name."""
    claims = _claimed_names(name)
    # https on localhost is the user's own computer, like http there.
    sites = {
        host
        for parts in map(urlsplit, redirect_uris)
        if parts.scheme == "https"
        and (host := (parts.hostname or "").lower())
        and not is_loopback_host(host)
    }
    if not claims or not sites:
        return None
    # Every brand a name claims must back its sites, so one brand's site can't
    # lend its backing to another. AutoGPT and Otto have no sites: beside a
    # brand they are the server's own name ("Claude (autogpt)"), and alone
    # they are never backed.
    brands = [claim for claim in claims if _CLAIMED_NAMES[claim][1]]
    for claim in brands or claims:
        label, domains = _CLAIMED_NAMES[claim]
        if not domains or not all(on_domain(site, domains) for site in sites):
            return label
    return None


def _misspelled_host(uri: str) -> bool:
    try:
        parts = urlsplit(uri)
        host = parts.hostname
    except ValueError:
        return False
    return (
        parts.scheme in ("http", "https")
        and bool(host)
        and not is_canonical_host(host or "")
    )


def _own_hosts() -> set[str]:
    """The platform's sites. Users are signed in there, so a page that acts on
    a code in its address, or sends the user onward with it, would hand the
    code over. Only these exact hosts: a self-hosted instance often sits on its
    company's domain, whose other sites can be the company's own clients, and
    OAUTH_BLOCKED_CLIENT_HOSTS refuses any that aren't. A local install's
    localhost is the user's own computer, so it isn't one."""
    urls = (settings.config.frontend_base_url, settings.config.platform_base_url)
    hosts = {(urlsplit(url).hostname or "").lower() for url in urls}
    return {host for host in hosts if host and not is_loopback_host(host)}


def _claimed_names(name: str) -> list[str]:
    """The well-known clients a name reads as. A word, or adjacent words run
    together, must spell one (Claude, Chat GPT, Auto-GPT, OpenAI), or a word
    must start with a long one (Claudecode, and so Claudette too); one only
    inside a word (Philanthropic) doesn't count. Otto is too common a start
    (Ottoman). A letter beyond ASCII that the lookalike table doesn't know is
    read as nothing or as any one letter, each on its own, so extra ones, ones
    put in place of letters, or both together don't hide the name."""
    readings = (_words(name), _words(name, unknown=_UNKNOWN))
    return [
        key
        for key, spelling in _SPELLINGS.items()
        if any(_reads_as(words, spelling) for words in readings)
    ]


def _words(text: str, unknown: str = "") -> list[str]:
    """The words the text reads as: lookalikes as the Latin letters they look
    like, accents and other compatibility forms folded away, camel case split,
    in lowercase. Any other letter beyond ASCII becomes `unknown`."""
    # Before NFKD as well, which turns some lookalikes (the lunate sigma Ϲ)
    # into letters that aren't.
    folded = unicodedata.normalize("NFKD", text.translate(_LOOKALIKES))
    ascii_text = "".join(_read(char, unknown) for char in folded.translate(_LOOKALIKES))
    lowered = _CAMEL_CASE.sub(" ", ascii_text).lower()
    return re.findall(rf"[a-z0-9{_UNKNOWN}]+", lowered.translate(_ASCII_LOOKALIKES))


def _read(char: str, unknown: str) -> str:
    """A character as the name reads: printable ASCII as it is, a letter
    beyond ASCII as `unknown`, and anything unseen (a control character, an
    accent, an invisible joiner) as nothing, so a caller's own control
    character can't stand in for the wildcard."""
    if char.isascii():
        return char if char.isprintable() else ""
    return unknown if char.isalpha() else ""


# Here rather than with the other constants, since it reads the names
# through _words.
_SPELLINGS = {key: "".join(_words(key)) for key in _CLAIMED_NAMES}


def _reads_as(words: list[str], spelling: str) -> bool:
    """Whether a word, or adjacent words run together, spell it, or, for a
    long one, a word starts with it."""
    if len(spelling) > 4 and any(_starts_with(word, spelling) for word in words):
        return True
    for start in range(len(words)):
        places, read = {(0, 0)}, 0
        for word in words[start:]:
            # An extra letter for each of the name's at most, so reading
            # stays short however long the text.
            read += len(word)
            if read > 2 * len(spelling):
                break
            places = _read_on(places, word, spelling)
            if not places:
                break
            if any(at == len(spelling) for at, _ in places):
                return True
    return False


def _starts_with(word: str, spelling: str) -> bool:
    places = {(0, 0)}
    for char in word[: 2 * len(spelling)]:
        places = _read_on(places, char, spelling)
        if any(at == len(spelling) for at, _ in places):
            return True
    return False


def _read_on(
    places: set[tuple[int, int]], text: str, spelling: str
) -> set[tuple[int, int]]:
    """Where reading on through the text can leave each place in the
    spelling, a place being the letters spelled so far and the unknown
    letters that stood for one. An unknown letter stands for nothing or for
    any one letter, but for one at most a third of the time: two of Claude's
    six letters, or Otto's one. More would read a word in another alphabet,
    all unknown letters, as the name."""
    for char in text:
        places = {step for place in places for step in _steps(place, char, spelling)}
    return places


def _steps(
    place: tuple[int, int], char: str, spelling: str
) -> Iterator[tuple[int, int]]:
    at, stood_in = place
    if char == _UNKNOWN:
        yield at, stood_in
        if at < len(spelling) and stood_in < len(spelling) // 3:
            yield at + 1, stood_in + 1
    elif at < len(spelling) and spelling[at] == char:
        yield at + 1, stood_in


def on_domain(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)
