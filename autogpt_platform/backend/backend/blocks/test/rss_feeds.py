"""Feeds for the tests of the RSS block, and a server that gives them to it."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from aiohttp import web

from backend.blocks import rss
from backend.blocks.rss import ReadRSSFeedBlock
from backend.data.execution import ExecutionContext
from backend.util.feed import reader
from backend.util.request_test_helpers import serve, trust_endpoints

DAY = 24 * 60
EVERYTHING = 100_000_000
NOW = datetime.now(timezone.utc)
NEW = (NOW - timedelta(hours=2)).strftime("%a, %d %b %Y %H:%M:%S GMT")
NEW_ISO = (NOW - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
# Dates that only feedparser's own readers know
NEW_KOREAN = (NOW + timedelta(hours=7)).strftime("%Y-%m-%d %p %I:%M:%S")
NEW_KOREAN = NEW_KOREAN.replace("AM", "오전").replace("PM", "오후")
NEW_ASCTIME = (NOW - timedelta(hours=2)).strftime("%a %b %d %H:%M:%S %Y")
OLD = "Mon, 01 Jan 2024 10:00:00 GMT"
OLD_ISO = "2024-01-01T10:00:00Z"
NAMESPACES = (
    ' xmlns:content="http://purl.org/rss/1.0/modules/content/"'
    ' xmlns:dc="http://purl.org/dc/elements/1.1/"'
    ' xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"'
)


def item(title: str, date: str = "", more: str = "") -> str:
    date = date and f"<pubDate>{date}</pubDate>"
    link = f"<link>https://feed.example/{title}</link>"
    return f"<item><title>{title}</title>{link}{date}{more}</item>"


def rss_feed(*entries: str, about: str = "", declaration: str = "") -> str:
    about = f"<title>Feed</title><link>https://feed.example/</link>{about}"
    return (
        f'{declaration}<rss version="2.0"{NAMESPACES}>'
        f"<channel>{about}{''.join(entries)}</channel></rss>"
    )


def atom_entry(title: str, date: str, more: str = "") -> str:
    return f"<entry><title>{title}</title><updated>{date}</updated>{more}</entry>"


def atom_feed(*entries: str, attributes: str = "") -> str:
    return (
        f'<feed xmlns="http://www.w3.org/2005/Atom"{attributes}>'
        f"<title>Feed</title>{''.join(entries)}</feed>"
    )


def rdf_feed(*entries: str) -> str:
    return (
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
        f' xmlns="http://purl.org/rss/1.0/"{NAMESPACES}>'
        '<channel rdf:about="https://feed.example/"><title>Feed</title></channel>'
        f"{''.join(entries)}</rdf:RDF>"
    )


def dc_item(title: str, date: str) -> str:
    return (
        f'<item rdf:about="https://feed.example/{title}"><title>{title}</title>'
        f"<dc:date>{date}</dc:date><dc:creator>Ann</dc:creator>"
        "<dc:subject>news</dc:subject></item>"
    )


SUMMARY = "<itunes:summary>S &amp;lt;b&amp;gt;</itunes:summary>"
ABOUT = f"{SUMMARY}<description>About</description>"
BOTH_TEXTS = (
    "<description>&lt;p&gt;Short &amp;amp; sweet&lt;/p&gt;</description>"
    "<itunes:summary>Short &amp; sweet</itunes:summary>"
    "<content:encoded><![CDATA[<p>All of it</p>]]></content:encoded>"
)

# Name: (feed, titles from the last day). Of these feedparser gets a part only.
READ_IN_PARTS = {
    "not in date order": (
        rss_feed(item("a", OLD), item("b", NEW), item("c", OLD), item("d", NEW)),
        ["b", "d"],
    ),
    "undated entries": (
        rss_feed(item("a"), item("b", NEW), item("c", OLD), item("d"), "<item/>"),
        ["b"],
    ),
    "a date that can't be read": (
        rss_feed(item("a", "soon"), item("b", NEW), item("c", OLD)),
        ["b"],
    ),
    "dates only feedparser reads": (
        rss_feed(item("a", OLD), item("b", NEW_KOREAN), item("c", NEW_ASCTIME)),
        ["b", "c"],
    ),
    "two dates, one old": (
        rss_feed(
            item("a", OLD, f"<dc:date>{NEW_ISO}</dc:date>"),
            item("b", NEW, f"<dc:date>{OLD_ISO}</dc:date>"),
            item("c", OLD),
        ),
        ["b"],
    ),
    "a date in pieces": (
        rss_feed(
            item("a", f"<!-- when -->{NEW[:9]}<!-- -->{NEW[9:]}"),
            item("b", f"<![CDATA[{NEW}]]>"),
            item("c", f"<![CDATA[{OLD}]]>"),
            # The year alone is a date too, and an old one
            item("d", f"{NEW_ASCTIME[:-4]}<!-- -->{NEW_ASCTIME[-4:]}"),
        ),
        ["a", "b", "d"],
    ),
    "atom": (
        atom_feed(
            atom_entry("a", OLD_ISO, f"<published>{OLD_ISO}</published>"),
            atom_entry(
                "b",
                NEW_ISO,
                '<link href="https://feed.example/b"/><id>urn:b</id>'
                "<author><name>Ann</name><email>ann@feed.example</email></author>"
                '<category term="news"/><summary type="html">&lt;i&gt;x</summary>'
                '<content type="xhtml"><div xmlns="http://www.w3.org/1999/xhtml">'
                "<p>Text</p></div></content>",
            ),
        ),
        ["b"],
    ),
    "rss 1.0, with entries outside the channel": (
        rdf_feed(dc_item("a", OLD_ISO), dc_item("b", NEW_ISO)),
        ["b"],
    ),
    "an image and a text field after the last entry": (
        rdf_feed(
            dc_item("a", OLD_ISO),
            dc_item("b", NEW_ISO),
            "<image><title>x</title></image><textinput><title>x</title></textinput>",
        ),
        ["b"],
    ),
    "entries in a cdata section and in a comment": (
        rss_feed(
            item("a", OLD, "<description><![CDATA[</item><item>]]></description>"),
            f"<!-- {item('no', NEW)} -->",
            item("b", NEW, f"<description><![CDATA[{item('no', NEW)}]]></description>"),
        ),
        ["b"],
    ),
    "xml:base on the feed": (
        atom_feed(
            atom_entry("a", OLD_ISO),
            atom_entry("b", NEW_ISO, '<link href="b"/>'),
            attributes=' xml:base="https://base.example/x/"',
        ),
        ["b"],
    ),
    "xml:base on an old entry": (
        atom_feed(
            atom_entry("a", OLD_ISO).replace(
                "<entry", '<entry xml:base="https://base.example/"'
            ),
            atom_entry("b", NEW_ISO, '<link href="b"/>'),
            atom_entry("c", OLD_ISO, "<rights>x</rights>"),
        ),
        ["b"],
    ),
    # Real podcast feeds have both, and their first entry reads differently for it
    "a summary of the feed itself": (
        rss_feed(
            item("a", OLD, BOTH_TEXTS),
            item("b", NEW, BOTH_TEXTS),
            item("c", NEW, BOTH_TEXTS),
            about=ABOUT,
        ),
        ["b", "c"],
    ),
    "a summary of the feed, and a new first entry": (
        rss_feed(item("a", NEW, BOTH_TEXTS), item("b", OLD, BOTH_TEXTS), about=ABOUT),
        ["a"],
    ),
    "text between entries": (
        rss_feed(
            item("a", OLD, BOTH_TEXTS),
            SUMMARY,
            item("b", NEW, BOTH_TEXTS),
            "<other><description>x</description></other>",
            item("c", OLD, BOTH_TEXTS),
            item("d", NEW, BOTH_TEXTS),
            about=ABOUT,
        ),
        ["b", "d"],
    ),
    "text between entries of a feed without a summary": (
        rss_feed(
            item("a", OLD, BOTH_TEXTS),
            SUMMARY,
            item("b", OLD, BOTH_TEXTS),
            SUMMARY,
            item("c", OLD, BOTH_TEXTS),
            item("d", NEW, BOTH_TEXTS),
            item("e", OLD, BOTH_TEXTS),
        ),
        ["d"],
    ),
    "a full text before the description": (
        rss_feed(
            item(
                "a",
                NEW,
                "<content:encoded>Full</content:encoded>"
                "<description>Short</description>",
            ),
            item("b", NEW, "<content:encoded>Full</content:encoded>"),
            item(
                "c",
                NEW,
                '<content:encoded a=">">Full</content:encoded>'
                "<description/><content:encoded/>",
            ),
            item("d", OLD),
        ),
        ["a", "b", "c"],
    ),
    "a bracket in an attribute": (
        rss_feed(
            item("a", OLD),
            '<item a="b>c"/>',
            item("d", NEW),
            '<item xml:base="https://base.example/" a="b>c"/>',
            item("e", NEW),
        ),
        ["d", "e"],
    ),
    "an entry of no namespace": (
        rss_feed('<item xmlns=""/>', item("a", NEW), SUMMARY, '<item xmlns=""/>'),
        ["a"],
    ),
}
# Name: (feed, titles from the last day). These have to be read whole.
READ_WHOLE = {
    "a doctype with entities": (
        rss_feed(
            item("a", OLD),
            item("b", NEW, "<description>By &me;</description>"),
            declaration='<!DOCTYPE rss [\n<!ENTITY me "Ann">\n]>\n',
        ),
        ["b"],
    ),
    "a doctype with an entity feedparser leaves out": (
        rss_feed(
            item("a", "&when;"),
            item("b", NEW),
            declaration=f"<!DOCTYPE rss [\n<!ENTITY when '{OLD}'>\n]>\n",
        ),
        ["b"],
    ),
    "not well-formed": (
        rss_feed(item("a", OLD), item("b", NEW, "<author>Ann & Bo</author>")),
        ["b"],
    ),
    "an entity that is not declared": (
        rss_feed(item("a", OLD), item("b", NEW, "<author>Ann&nbsp;Bo</author>")),
        ["b"],
    ),
    "a prefix that is not declared": (
        rss_feed(item("a", OLD), item("b", NEW, "<x:y>z</x:y>")),
        ["b"],
    ),
    "truncated": (rss_feed(item("a", OLD), item("b", NEW), item("c", NEW))[:-60], None),
    "markup in a description": (
        rss_feed(
            item("a", OLD, "<description><title>x</title></description>"),
            item("b", NEW),
        ),
        ["b"],
    ),
    "a prefix with two meanings": (
        rss_feed(
            item("a", OLD, '<dc:x xmlns:dc="https://other.example/"/>'),
            item("b", NEW, "<dc:creator>Ann</dc:creator>"),
        ),
        ["b"],
    ),
    "a text field between entries": (
        rdf_feed(
            dc_item("a", OLD_ISO),
            "<textinput><title>x</title></textinput>",
            dc_item("b", NEW_ISO),
        ),
        ["b"],
    ),
    "an entry in an entry": (
        rss_feed(item("a", OLD, item("b", NEW)), item("c", NEW)),
        None,
    ),
    "a version set by an old entry": (
        "<channel><title>Feed</title>"
        '<item xmlns="http://purl.org/rss/1.0/"><title>a</title>'
        f"<pubDate>{OLD}</pubDate></item>{item('b', NEW)}</channel>",
        ["b"],
    ),
}
ACCENTS = [
    item("a", OLD, "<author>Été</author>"),
    item("b", NEW, "<author>Zoë</author>"),
]


def declared(encoding: str) -> str:
    return rss_feed(
        *ACCENTS, declaration=f'<?xml version="1.0" encoding="{encoding}"?>\n'
    )


def odd(body: bytes) -> bytes:
    """An even number of bytes could be UTF-16 after all, though not one that reads."""
    return body if len(body) % 2 else body + b" "


ENCODED = {
    "utf-8 with a mark": b"\xef\xbb\xbf" + declared("utf-8").encode(),
    "nothing declared": rss_feed(*ACCENTS).encode(),
    "latin-1": declared("iso-8859-1").encode("latin-1"),
    "windows-1252": declared("windows-1252").encode("cp1252"),
    "utf-16 with a mark": declared("utf-16").encode("utf-16"),
    "utf-16 without a mark": declared("utf-16").encode("utf-16-be"),
    "utf-16 with nothing declared": rss_feed(*ACCENTS).encode("utf-16"),
    "utf-32": declared("utf-32").encode("utf-32"),
    "ebcdic": declared("cp037").encode("cp037"),
    # Servers that convert a feed and leave its declaration as it was
    "utf-8 declared as utf-16": odd(declared("utf-16").encode()),
    "latin-1 declared as utf-8": declared("utf-8").encode("latin-1"),
    "cyrillic declared as utf-8": rss_feed(
        item("b", NEW, "<author>Новости дня, коротко и ясно</author>"),
        declaration='<?xml version="1.0" encoding="utf-8"?>\n',
    ).encode("cp1251"),
    "an encoding nobody knows": declared("x-none").encode(),
    "an encoding that isn't for text": declared("zlib").encode(),
}


async def read_with_the_block(
    monkeypatch: pytest.MonkeyPatch, body: bytes, minutes: int
) -> dict[str, list]:
    """The outputs of the block for the feed *body*, served by a local server. It's
    read in this process, where a test can change the reader and measure its time."""

    async def answer(_: web.Request) -> web.Response:
        return web.Response(body=body, content_type="application/rss+xml")

    app = web.Application()
    app.router.add_get("/feed.xml", answer)
    runner, base = await serve(app)
    trust_endpoints(monkeypatch, "127.0.0.1")
    monkeypatch.setattr(
        rss,
        "read_feed_in_process",
        AsyncMock(side_effect=lambda *given: reader.read_feed(*given)),
    )
    given = {
        "rss_url": f"{base}/feed.xml",
        "time_period": minutes,
        "polling_rate": 1,
        "run_continuously": False,
    }
    outputs: dict[str, list] = {"entry": []}
    try:
        async for name, value in ReadRSSFeedBlock().execute(
            given, execution_context=ExecutionContext()
        ):
            if name == "entry":
                outputs["entry"].append(value)
            else:
                outputs[name] = value
    finally:
        await runner.cleanup()
    assert outputs["entry"] == outputs["entries"]
    return outputs
