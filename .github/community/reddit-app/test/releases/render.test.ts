import { describe, expect, it } from "vitest";
import { REPOSITORY } from "../../src/github";
import { DEFAULTS } from "../../src/releases/config";
import {
  AUTOMATIC_LINE,
  BODY_LIMIT,
  BREAKING_LINE,
  FULL_NOTES,
  MORE_NOTES,
  breakMentions,
  convertSection,
  headings,
  isPlatformTag,
  linkAllowed,
  render,
  sectionAfter,
  titleOf,
} from "../../src/releases/render";
import { NOTES, fixture, highlightsNotes } from "../world";

// The Discord script's rendering tests (test_release_discord_post.py), on the
// same fixtures, with Reddit's limit and mentions.

const TAG = "autogpt-platform-beta-v0.12.1";
const LINK = `https://github.com/${REPOSITORY}/releases/tag/${TAG}`;
const PLAIN = { repository: REPOSITORY, footer: "" };
// The default footer as r/AutoGPT gets it.
const FOOTER = DEFAULTS.releasesFooter.replaceAll("{subreddit}", "autogpt");
const WITH_FOOTER = { repository: REPOSITORY, footer: FOOTER };
const ZWSP = "\u200b";
const VERSIONS = ["v0.8.3", "v0.9.0", "v0.10.0", "v0.11.1", "v0.11.3", "v0.12.0", "v0.12.1", "v0.12.2"];
const WITH_HIGHLIGHTS = ["v0.12.0", "v0.12.1"];

function highlightsOf(notes: string): string {
  return render(TAG, notes, PLAIN).highlights;
}

function sectionOf(notes: string): string {
  const lines = notes.split("\n");
  const start = headings(lines).find(({ level, text }) => level === 2 && text.toLowerCase().includes("highlights"));
  if (!start) throw new Error("no Highlights section");
  return convertSection(sectionAfter(lines, start.index, 2)).text;
}

describe("the fixtures", () => {
  it("fit a post, and only v0.12.0 and v0.12.1 have highlights", () => {
    for (const version of VERSIONS) {
      const rendered = render(`autogpt-platform-beta-${version}`, fixture(version), WITH_FOOTER);
      const has = WITH_HIGHLIGHTS.includes(version);
      expect(rendered.body.length, version).toBeLessThanOrEqual(BODY_LIMIT);
      expect(Boolean(rendered.highlights), version).toBe(has);
      expect(rendered.found, version).toBe(has);
      if (!has) expect(rendered.body.length, version).toBeLessThan(500);
    }
    expect(render(TAG, "## Notes\n\nJust text.\n", PLAIN).highlights).toBe("");
  });

  it("take v0.12.0's whole section, which stops at the rule and keeps Work in progress", () => {
    const section = sectionOf(fixture("v0.12.0"));
    expect(section).toContain("Work in progress:");
    expect(section).not.toContain("Security");
    expect(section).not.toContain("TRUST_X_FORWARDED_FOR"); // the breaking change stays in the notes
    const rendered = render("autogpt-platform-beta-v0.12.0", fixture("v0.12.0"), PLAIN);
    expect(rendered.highlights).toBe(section);
    expect(rendered.body).toContain(`[${FULL_NOTES}](`);
  });

  it("copy only the highlights from the notes", () => {
    for (const version of WITH_HIGHLIGHTS) {
      const tag = `autogpt-platform-beta-${version}`;
      const rendered = render(tag, fixture(version), WITH_FOOTER);
      expect(rendered.body.startsWith(`${rendered.highlights}\n\n`), version).toBe(true);
      const tail = rendered.body.slice(rendered.highlights.length);
      expect(tail).toBe(
        `\n\n${version === "v0.12.0" ? `${BREAKING_LINE}\n\n` : ""}[${FULL_NOTES}](https://github.com/${REPOSITORY}/releases/tag/${tag})\n\n${FOOTER}\n\n${AUTOMATIC_LINE}`,
      );
    }
  });
});

describe("the Highlights section", () => {
  it("is found in each heading form, and only at level 2 outside code and comments", () => {
    for (const heading of ["## Highlights", "## ✨ Highlights", "## highlights", "##  ✨ Highlights ##"]) {
      expect(highlightsOf(`${heading}\n\n- **Kept.** Text.\n`), heading).toContain("Kept.");
    }
    for (const notes of [
      "### Highlights\n\n- **Kept.** Text.\n",
      "```\n## Highlights\n\n- **Kept.** Text.\n```\n",
      "<!--\n## Highlights\n\n- **Kept.** Text.\n-->\n",
      "Intro <!-- a note\n## Highlights\n- **Kept.** Text.\n-->\n",
    ]) {
      const rendered = render(TAG, notes, PLAIN);
      expect(rendered.highlights, notes).toBe("");
      expect(rendered.found, notes).toBe(false);
    }
    for (const notes of ["## Highlights\n\n## Next\n\nText.\n", highlightsNotes("odd ](x) text")]) {
      const rendered = render(TAG, notes, PLAIN);
      expect(rendered.highlights, notes).toBe("");
      expect(rendered.found, notes).toBe(true);
    }
  });

  it("isn't closed by a different code fence", () => {
    for (const notes of [
      "~~~\n```\n## Highlights\n- **Sample.** Text.\n~~~\n",
      "````\n```\n## Highlights\n- **Sample.** Text.\n````\n",
      "```\n```js\n## Highlights\n- **Sample.** Text.\n```\n",
    ]) {
      expect(render(TAG, notes, PLAIN).found, notes).toBe(false);
    }
    expect(highlightsOf("~~~\n```\n~~~\n## Highlights\n- **Real.** Text.\n")).toContain("Real.");
  });

  it("leaves out what a comment opened on the heading line hides", () => {
    const text = highlightsOf("## Highlights <!-- draft\n- not ready to announce\n-->\n- **Real.** Highlight.\n");
    expect(text).toContain("Real.");
    expect(text).not.toContain("not ready");
    expect(text).not.toContain("-->");
  });

  it("isn't ended by a heading or rule inside a comment", () => {
    const text = highlightsOf("## Highlights\n\n- **One.** Text.\n<!--\n## Hidden\n---\n-->\n- **Two.** Text.\n\n## Next\n");
    expect(text).toContain("One.");
    expect(text).toContain("Two.");
    expect(text).not.toContain("Hidden");
  });

  it("is read up to 20,000 characters, and never split inside a link", () => {
    const head = "- **Kept.** Text.\n";
    const image = "![i](https://agpt.co/i.png)\n";
    const link = "- See [the docs](https://docs.agpt.co/platform/getting-started) now.";
    const images = Math.floor((20_000 - 200) / image.length);
    // A plain line pads the text so the cut falls ten characters into the link's URL.
    const pad = 20_000 - 10 - link.indexOf("](") - 1 - head.length - images * image.length;
    const section = `${head}${image.repeat(images)}${"p".repeat(pad)}\n${link}\n`;
    expect(section.length - link.length - 1).toBeLessThan(20_000);
    expect(section.length).toBeGreaterThan(20_000);
    const converted = sectionOf(`## Highlights\n${section}`);
    expect(converted).toContain("Kept.");
    expect(converted).not.toContain("the docs");
  });

  it("makes its headings bold lines of their own", () => {
    const text = highlightsOf("## ✨ Highlights\n\nIntro line.\n### New: Experts\n- **One.** Text.\n#### Also\nMore.\n");
    expect(text).toBe("Intro line.\n\n**New: Experts**\n\n- **One.** Text.\n\n**Also**\n\nMore.");
  });

  it("drops images, HTML and code fences, and flattens tables", () => {
    const text = highlightsOf(
      "## Highlights\n\n- **One.** ![shot](https://agpt.co/a.png) Text <b>bold</b>.\n```\ncode\n```\n| A | B |\n|---|---|\n| 1 | 2 |\n",
    );
    expect(text).toBe("- **One.**  Text bold.\ncode\nA — B\n1 — 2");
  });

  it("leaves no tag that taking out another one put together", () => {
    const text = highlightsOf(highlightsNotes("**One.** <<b>script>x<</b>/script> and <<i>img src=x>"));
    expect(text).not.toMatch(/<\/?[A-Za-z]/);
    expect(text).toContain("**One.**");
  });
});

describe("the post", () => {
  it("is the highlights, the notes link, the footer and the automatic line", () => {
    const rendered = render(TAG, NOTES, WITH_FOOTER);
    expect(rendered.title).toBe("AutoGPT Platform v0.12.1 is out");
    expect(rendered.body).toBe(
      "- **Faster sign-up.** Fewer steps. (#1)\n" +
        "- **More tools.** Otto connects to more services. (#2)\n\n" +
        `[${FULL_NOTES}](${LINK})\n\n` +
        "Try it on [agpt.co](https://agpt.co/?utm_source=reddit&utm_medium=social&utm_campaign=shipped&utm_content=r-autogpt), " +
        "or self-host from [GitHub](https://github.com/Significant-Gravitas/AutoGPT).\n\n" +
        AUTOMATIC_LINE,
    );
  });

  it("is the link onwards when the notes have no usable highlights", () => {
    for (const notes of [fixture("v0.12.2"), "u/someone **x**", null, "## Highlights\n\n## Next\n"]) {
      expect(render(TAG, notes, PLAIN).body, String(notes)).toBe(`[${FULL_NOTES}](${LINK})\n\n${AUTOMATIC_LINE}`);
    }
  });

  it("names the version from the tag, never from the notes", () => {
    expect(titleOf("autogpt-platform-beta-v0.12.5")).toBe("AutoGPT Platform v0.12.5 is out");
    expect(titleOf("autogpt-platform-v1.0.0")).toBe("AutoGPT Platform v1.0.0 is out");
    expect(render(TAG, "# v9.9.9 is the best\n\n## Highlights\n\n- **x.** y\n", PLAIN).title).toBe("AutoGPT Platform v0.12.1 is out");
  });

  it("links the notes in the repository it was given", () => {
    const rendered = render("autogpt-platform-v9.9.1", NOTES, { repository: "someone/scratch", footer: "" });
    expect(rendered.body).toContain("[Full release notes](https://github.com/someone/scratch/releases/tag/autogpt-platform-v9.9.1)");
  });

  it("says when the notes have a breaking change", () => {
    for (const [notes, expected] of [
      [fixture("v0.12.0"), true],
      [fixture("v0.12.1"), false],
      [`${NOTES}\n### ⚠️ Breaking Changes\n- Set a new variable.\n`, true],
    ] as const) {
      expect(render(TAG, notes, PLAIN).body.includes(`\n\n${BREAKING_LINE}\n\n[`)).toBe(expected);
    }
    // A post cut to its link drops the line with the highlights.
    expect(render(TAG, "## ⚠️ Breaking Changes\n- Set it.\n", PLAIN).body).not.toContain(BREAKING_LINE);
  });

  it("loses whole bullets from the end past 10,000 characters, and says so in the link", () => {
    const bullets = Array.from({ length: 60 }, (_, i) => `**Item ${i}.** ${"word ".repeat(40)}`);
    for (const notes of [highlightsNotes(...bullets), `${highlightsNotes(...bullets)}## Breaking changes\n`]) {
      const rendered = render(TAG, notes, WITH_FOOTER);
      expect(rendered.body.length).toBeLessThanOrEqual(BODY_LIMIT);
      expect(rendered.body).toContain(`\n\n[${MORE_NOTES}](${LINK})\n\n`);
      expect(rendered.highlights).toContain("Item 0.");
      expect(rendered.highlights).not.toContain("Item 59.");
      for (const line of rendered.highlights.split("\n")) {
        expect(line.startsWith("- ") && line.trimEnd().endsWith("word"), line.slice(-30)).toBe(true);
      }
    }
    // Room for one more bullet is used: the cut leaves less than a bullet free.
    const rendered = render(TAG, highlightsNotes(...bullets), PLAIN);
    expect(rendered.body.length + `\n- ${bullets[0]}`.length).toBeGreaterThan(BODY_LIMIT);
  });

  it("keeps highlights that fit whole", () => {
    const bullets = Array.from({ length: 6 }, (_, i) => `**Item ${i}.** ${"word ".repeat(40)}`);
    const rendered = render(TAG, highlightsNotes(...bullets), PLAIN);
    expect(rendered.highlights).toContain("Item 5.");
    expect(rendered.body).toContain(`[${FULL_NOTES}](${LINK})`);
  });

  it("posts nothing from the notes when the first item alone is too long", () => {
    for (const size of [10_500, 25_000]) {
      const rendered = render(TAG, highlightsNotes("x".repeat(size)), PLAIN);
      expect(rendered.highlights, String(size)).toBe("");
      expect(rendered.found, String(size)).toBe(true);
      expect(rendered.removed.some((item) => item.includes("too long")), String(size)).toBe(true);
    }
  });

  it("has a digest that follows only what the post takes from the notes", () => {
    const base = render(TAG, NOTES, PLAIN).digest;
    expect(base).toMatch(/^[0-9a-f]{64}$/);
    expect(render(TAG, NOTES, PLAIN).digest).toBe(base);
    expect(render(TAG, NOTES.replace("Fix a typo", "Fix two typos"), PLAIN).digest).toBe(base);
    expect(render(TAG, NOTES.replace("Fewer steps", "Far fewer steps"), PLAIN).digest).not.toBe(base);
    // A new footer reaches a post with its next edit, without one of its own.
    expect(render(TAG, NOTES, { repository: REPOSITORY, footer: "Something else." }).digest).toBe(base);
  });
});

describe("mentions", () => {
  it("are broken so nobody is pinged", () => {
    const rendered = render(
      TAG,
      highlightsNotes(
        "Thanks u/someone, /u/other and U/Caps",
        "[u/linked](https://agpt.co/x) and (u/inside) and\tu/tabbed",
        "Join r/AutoGPT",
        "Ask _u/emphasised_",
      ),
      PLAIN,
    );
    expect(rendered.highlights).not.toMatch(/(\/u|(?<![\p{L}\p{N}/])u)\/[A-Za-z0-9_-]/iu);
    expect(rendered.highlights).toContain(`_u${ZWSP}/emphasised_`);
    expect(rendered.highlights).toContain(`u${ZWSP}/someone`);
    expect(rendered.highlights).toContain(`/u${ZWSP}/other`);
    expect(rendered.highlights).toContain(`U${ZWSP}/Caps`);
    expect(rendered.highlights).toContain(`[u${ZWSP}/linked](https://agpt.co/x)`);
    expect(rendered.highlights).toContain("r/AutoGPT");
  });

  it("are left alone inside words, and broken after any slash", () => {
    expect(breakMentions("menu/item bu/x")).toBe("menu/item bu/x");
    expect(breakMentions("about/u/x a/u/name")).toBe(`about/u${ZWSP}/x a/u${ZWSP}/name`);
  });
});

describe("links", () => {
  const ALLOWED = [
    "https://github.com/Significant-Gravitas/AutoGPT/pull/16861",
    "https://github.com/Significant-Gravitas/AutoGPT/issues/12",
    "https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.1",
    "https://github.com/Significant-Gravitas/AutoGPT/compare/autogpt-platform-beta-v0.12.0...autogpt-platform-beta-v0.12.1",
    "https://github.com/Significant-Gravitas/AutoGPT/blob/master/docs/platform/client-ip.md",
    "https://github.com/Significant-Gravitas/AutoGPT/tree/dev/autogpt_platform",
    "https://github.com/Significant-Gravitas/AutoGPT/blob/master/docs/platform/getting-started.md#upgrading",
    "https://agpt.co",
    "https://agpt.co/",
    "https://docs.agpt.co/platform/x",
    "https://platform.agpt.co/library",
    "https://discord.gg/autogpt",
  ];
  const REFUSED = [
    "https://discord.gg/autogptfake",
    "https://github.com/Significant-Gravitas/AutoGPT/blob/0123456789abcdef0123456789abcdef01234567/x.md",
    "https://github.com/Significant-Gravitas/AutoGPT/archive/refs/heads/master.zip",
    "https://github.com/Significant-Gravitas/AutoGPT/releases/download/autogpt-platform-beta-v0.12.1/x.exe",
    "https://github.com/Significant-Gravitas/AutoGPT/wiki/Page",
    "https://github.com/Significant-Gravitas/AutoGPT/blob/master/../../other/repo",
    "https://github.com/Significant-Gravitas/AutoGPT/blob/master/%2e%2e/x",
    "https://agpt.co:8443/x",
    "https://agpt.co@evil.example/",
    "https://agpt.co\\evil",
    "https://agpt.co/redirect?to=https://evil.example",
    "https://аgpt.co/",
    "https://evil.agpt.co/",
    "http://agpt.co/",
    "https://github.com/Significant-Gravitas/AutoGPT-fork/pull/1",
    "https://github.com/someone/AutoGPT/pull/1",
  ];

  it("keep the allowed shapes", () => {
    for (const url of ALLOWED) {
      expect(linkAllowed(url), url).toBe(true);
      expect(highlightsOf(highlightsNotes(`See [the page](${url}) now.`)), url).toContain(`[the page](${url})`);
    }
  });

  it("drop every other shape, keeping the text", () => {
    for (const url of REFUSED) {
      expect(linkAllowed(url), url).toBe(false);
      const text = highlightsOf(highlightsNotes(`See [the page](${url}) now.`, `Bare ${url} too.`));
      expect(text.replaceAll("](https://github.com/Significant-Gravitas/AutoGPT/pull/", ""), url).not.toContain("](http");
      expect(text, url).toContain("See the page now.");
    }
  });

  it("are checked on the output, not the input", () => {
    for (const bullet of [
      "[https://evil.example](https://evil.example)",
      "go to https://ev<!-- -->il.example now",
      "[[nested](https://evil.example)](https://agpt.co)",
      String.raw`\[x\](https://evil.example)`,
      "[agpt.co](https://evil.example)",
    ]) {
      const text = highlightsOf(highlightsNotes(bullet, "**Kept.** Text."));
      expect(text, bullet).not.toContain("evil");
      for (const [, target] of text.matchAll(/\]\(([^)]*)\)/g)) expect(linkAllowed(target), `${bullet} -> ${target}`).toBe(true);
    }
  });

  it("never come from a reference: definitions are dropped, and reference links keep only their text", () => {
    const TARGETS = [
      "//evil.example/path",
      "mailto:ops@evil.example",
      "evil.example/path",
      "https://evil.example/path",
      "<https://evil.example/path>",
      "https://agpt.co/",
    ];
    for (const target of TARGETS) {
      for (const [bullet, definition] of [
        ["See [the docs][d] now.", `[d]: ${target}`],
        ["See [the docs][] now.", `[The  Docs]: ${target}`],
        ["See [the docs][D] now.", `   [d]: ${target} "Title"`],
        ["See [the docs][d] now.", `> [d]: ${target}`],
        ["See [the docs][d] now.", `- [d]: ${target}`],
        ["See [the docs][d] now.", `1. - [d]:\n  ${target}`],
        ["See [the docs][d] now.![logo][d]", `[d]: ${target}`],
      ]) {
        const notes = `## ✨ Highlights\n\n- ${bullet}\n\n${definition}\n`;
        const { highlights, body } = render(TAG, notes, PLAIN);
        expect(highlights, `${definition} | ${bullet}`).toContain("See the docs now.");
        expect(highlights, definition).not.toMatch(/\]\[|\]:|evil|agpt\.co/);
        expect(body, definition).not.toContain("evil");
      }
    }
  });

  it("never come from a definition with escaped quotes, a spaced <target>, a title over two lines or an escaped bracket", () => {
    for (const [bullet, definition] of [
      ["See [d] now.", String.raw`[d]: //evil.example/path "Say \"hi\""`],
      ["See [d] now.", String.raw`[d]: //evil.example/path 'It\'s'`],
      ["See [d] now.", `[d]: <//evil.example/a path> "Title"`],
      ["See [d] now.", `[d]: //evil.example/path "It's a title\nover two lines"`],
      ["See [d] now.", `- [d]: //evil.example/path (A title\nover two lines)`],
      ["See [d] now.", `[d]:\n<//evil.example/a path>`],
      [String.raw`See [a\]b] now.`, String.raw`[a\]b]: //evil.example/path`],
    ]) {
      const notes = `## ✨ Highlights\n\n- ${bullet}\n\n${definition}\n`;
      const { highlights, body } = render(TAG, notes, PLAIN);
      expect(highlights, definition).toContain(bullet);
      expect(body, definition).not.toContain("evil");
    }
    // A quoted word in a sentence after a label isn't a title.
    expect(highlightsOf(highlightsNotes('[Beta]: the "Agent Builder" editor, for everyone'))).toContain(
      '[Beta]: the "Agent Builder" editor, for everyone',
    );
  });

  it("leave out a footer too long for the post, and say so", () => {
    const rendered = render(TAG, NOTES, { repository: REPOSITORY, footer: "x".repeat(BODY_LIMIT) });
    expect(rendered.body.length).toBeLessThanOrEqual(BODY_LIMIT);
    expect(rendered.body).not.toContain("xxx");
    expect(rendered.highlights).toContain("Faster sign-up");
    expect(rendered.removed).toContain("the footer: too long for the post");
  });

  it("are checked in linear time on a long line that looks like a definition", () => {
    const started = Date.now();
    // Nothing in either line is a definition, so every way of reading it fails.
    render(TAG, highlightsNotes("**Kept.** Text.", `${']:"'.repeat(2_000)} a" b`, `[a]: ${'x"'.repeat(2_000)} a" b`), PLAIN);
    expect(Date.now() - started).toBeLessThan(2_000);
  });

  it("never come from a bare www. domain after punctuation", () => {
    const text = highlightsOf(highlightsNotes("See -www.evil.example, _www.evil.example_ and /www.evil.example now."));
    expect(text).not.toContain("evil");
    expect(text).toContain("See -");
  });

  it("never come from a definition whose label spans lines", () => {
    const notes = "## ✨ Highlights\n\n- **New.** See [the\ndocs] now.\n\n[the\ndocs]: //evil.example/path\n";
    const { highlights } = render(TAG, notes, PLAIN);
    expect(highlights).toContain("**New.**");
    expect(highlights).not.toContain("evil");
  });

  it("drop the highlights when a reference is left in the output", () => {
    for (const bullet of ["See [the docs][nowhere] now.", "Index it as `cell[0][1]`."]) {
      const rendered = render(TAG, highlightsNotes(bullet, "**Kept.** Text."), PLAIN);
      expect(rendered.highlights, bullet).toBe("");
      expect(rendered.removed, bullet).toContain("the whole highlights text: a link or a mention could not be checked");
    }
    // A label and a colon in a sentence aren't a definition.
    expect(highlightsOf(highlightsNotes("[Beta]: a new editor, for everyone"))).toContain("[Beta]: a new editor, for everyone");
  });

  it("drop protocol-relative and mailto: targets, keeping the text", () => {
    const text = highlightsOf(highlightsNotes("[the docs](//evil.example/path) and [mail us](mailto:ops@evil.example)"));
    expect(text).toContain("the docs and mail us");
    expect(text).not.toContain("evil");
  });

  it("aren't kept when their text names another domain", () => {
    expect(highlightsOf(highlightsNotes("[docs.agpt.co/fake](https://agpt.co/real)"))).not.toContain("](https://agpt.co/real)");
  });

  it("include a bare www. domain, which Reddit links too", () => {
    for (const bullet of ["Visit www.evil.example today.", "[www.agpt.co](https://agpt.co) and (www.evil.example/x)"]) {
      const text = highlightsOf(highlightsNotes(bullet, "**Kept.** Text."));
      expect(text, bullet).toContain("Kept.");
      expect(text, bullet).not.toMatch(/www\./i);
    }
    // Inside a word or an allowed link's address it isn't one.
    expect(highlightsOf(highlightsNotes("aww.yes and https://agpt.co/www.html"))).toContain("aww.yes and https://agpt.co/www.html");
  });
});

describe("tags", () => {
  it("are platform release tags only", () => {
    for (const tag of ["autogpt-platform-beta-v0.12.1", "autogpt-platform-beta-v0.12.2", "autogpt-platform-v1.0.0"]) {
      expect(isPlatformTag(tag), tag).toBe(true);
    }
    for (const tag of [
      "preview-seed-fixture",
      "local-executor-v1.0.0",
      "v0.6.44",
      "autogpt-platform-beta-v1.2",
      "xautogpt-platform-beta-v1.2.3",
      "autogpt-platform-beta-v0.12.1\n",
      "autogpt-platform-beta-v0.١٢.1",
    ]) {
      expect(isPlatformTag(tag), tag).toBe(false);
    }
  });
});

describe("large notes", () => {
  it("render quickly", () => {
    const hl = "## ✨ Highlights\n\n";
    for (const notes of [
      `${hl}${`- **Item.** ${"word ".repeat(20)}\n`.repeat(1200)}`.slice(0, 125_000),
      `${hl}${`- ${"😀".repeat(60)}\n`.repeat(2050)}`,
      `# ${"#".repeat(124_997)}x`,
      `${hl}- ${"a.".repeat(62_500)}`,
      `${hl}- [a](${" ".repeat(125_000)}`,
      `${hl}- ${"<a".repeat(62_500)}`,
    ]) {
      const start = performance.now();
      render(TAG, notes, PLAIN);
      expect(performance.now() - start, notes.slice(0, 40)).toBeLessThan(2_000);
    }
  });
});
