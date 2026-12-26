import { createHash } from "node:crypto";
import { REPOSITORY } from "../github";

// The rules here are the Discord script's (.github/workflows/scripts/
// release_discord_post.py), written again for Node. A change to them changes
// both; docs/engineering/release-announcements.md says so.

// Reddit allows 40,000 characters; a release post is kept far shorter.
export const BODY_LIMIT = 10_000;
// How much of a Highlights section is read, in code points.
const SECTION_CHARS = 20_000;
export const FULL_NOTES = "Full release notes";
// The link's text when highlights were left out to fit.
export const MORE_NOTES = "More in the full release notes";
export const BREAKING_LINE = "**Self-hosting?** This release has a breaking change. See the notes.";
export const AUTOMATIC_LINE = "*This post was made automatically from the release notes.*";
const ZWSP = "\u200b";

const TAG_RE = /^autogpt-platform-(?:beta-)?v([0-9]+)\.([0-9]+)\.([0-9]+)$/;

export function isPlatformTag(tag: string): boolean {
  return TAG_RE.test(tag);
}

export function versionOf(tag: string): string {
  const match = TAG_RE.exec(tag);
  if (!match) throw new Error("not a platform release tag");
  return `v${BigInt(match[1])}.${BigInt(match[2])}.${BigInt(match[3])}`;
}

export function titleOf(tag: string): string {
  return `AutoGPT Platform ${versionOf(tag)} is out`;
}

// Orders two versions such as "v0.12.5": below zero when `a` is the older.
export function compareVersions(a: string, b: string): number {
  const parts = (version: string): bigint[] =>
    (/^v([0-9]+)\.([0-9]+)\.([0-9]+)$/.exec(version) ?? ["", "0", "0", "0"]).slice(1).map((part) => BigInt(part));
  const [x, y] = [parts(a), parts(b)];
  for (let index = 0; index < 3; index++) {
    if (x[index] !== y[index]) return x[index] < y[index] ? -1 : 1;
  }
  return 0;
}

// --- Links -------------------------------------------------------------------

const PLATFORM_TAG = String.raw`autogpt-platform-(?:beta-)?v[0-9]+\.[0-9]+\.[0-9]+`;
const SEGMENTS = String.raw`(?:/[A-Za-z0-9._-]+)`;
const FRAGMENT = String.raw`(?:#[A-Za-z0-9._-]+)?`;
// A link survives only if the whole URL matches one of these. Nothing is
// matched by prefix. Add a shape here, with a test, to allow more.
const ALLOWED_LINKS = [
  new RegExp(String.raw`^https://github\.com/${REPOSITORY}/(?:pull|issues)/[0-9]{1,7}$`),
  new RegExp(String.raw`^https://github\.com/${REPOSITORY}/releases/tag/${PLATFORM_TAG}$`),
  new RegExp(String.raw`^https://github\.com/${REPOSITORY}/(?:blob|tree)/(?:master|dev)${SEGMENTS}+${FRAGMENT}$`),
  new RegExp(String.raw`^https://(?:agpt\.co|docs\.agpt\.co|platform\.agpt\.co)${SEGMENTS}*/?${FRAGMENT}$`),
  /^https:\/\/discord\.gg\/autogpt$/,
];
// Compare links hold `...` between the tags, so they have a shape of their own
// and skip the check below, which refuses `..` anywhere else.
const COMPARE_LINK = new RegExp(String.raw`^https://github\.com/${REPOSITORY}/compare/${PLATFORM_TAG}\.\.\.${PLATFORM_TAG}$`);
const REFUSED_IN_LINKS = /@|\\|%2e|\.\.|\/\.\/|\/\.$|\?|:[0-9]|[^\x21-\x7e]/i;

// Python's \w and \b count any Unicode letter or number as a word character.
const WORD = String.raw`[\p{L}\p{N}_]`;
const BOUNDARY = String.raw`(?:(?<=${WORD})(?!${WORD})|(?<!${WORD})(?=${WORD}))`;
const LINK_RE = /\[([^[\]\n]*)\]\(\s*<?([^()\s<>]*)>?(?:\s+"[^"\n]*")?\s*\)/g;
const BARE_URL_RE = new RegExp(String.raw`(?<!${WORD})[a-z][a-z0-9+.-]*://[^\s<>()[\]]+`, "giu");
// Reddit also links a bare www. domain, after punctuation too, and none fits
// an allowed shape.
const BARE_WWW_RE = new RegExp(String.raw`(?<![\p{L}\p{N}])www\.[^\s<>()[\]]+`, "giu");
const AUTOLINK_RE = /<([a-z][a-z0-9+.-]*:\/\/[^\s<>]+)>/gi;
const DOMAIN_RE = new RegExp(String.raw`${BOUNDARY}((?:[a-z0-9-]+\.)+[a-z]{2,})${BOUNDARY}`, "giu");
const IMAGE_RE = /!\[[^\]\n]*\]\([^)\n]*\)/g;
// A reference link's definition, such as `[1]: https://example.com "Title"`,
// also in quotes and list items. Reddit links what it defines. Its target
// may be on the next line instead, or in <> with spaces. Its label may hold
// an escaped bracket. The target is the only word before the title, so
// "[Beta]: a new editor" is a sentence, not a definition.
//
// A title runs from its quote or bracket to the end of the line. Either it
// ends there with a closing quote or bracket, escaped quotes inside and all,
// or it isn't closed and goes on over the next lines.
//
// The target is taken whole, through a lookahead, and a label ends at its
// line's first "]", so a long line takes linear time. A pattern that could
// give back part of the target, or try every "]:" in a line, takes cubic time.
const TITLE = String.raw`(?:"(?:.*["')]|(?:[^"\\\n]|\\.)*)|'(?:.*["')]|(?:[^'\\\n]|\\.)*)|\((?:.*["')]|(?:[^()\\\n]|\\.)*))?`;
const DEFINITION_END = String.raw`\]:[ \t]*(?:(?=(?<target><.*|\S+))\k<target>)?[ \t]*${TITLE}[ \t]*$`;
const REFERENCE_DEF_RE = new RegExp(
  String.raw`^(?:[ \t]*(?:>|(?:[*+-]|[0-9]{1,9}[.)])(?=[ \t])))*[ \t]*\[(?<label>[^\]\n]+|(?:[^\]\\\n]|\\.)+)${DEFINITION_END}`,
);
// The last line of a definition whose label spans lines: `docs]: url` after
// a line `[the`. Its label ends at the line's first "]", or its first
// unescaped one.
const REFERENCE_DEF_END_RE = new RegExp(String.raw`^(?:[^[\]\n]*|(?:[^[\]\\\n]|\\.)*)${DEFINITION_END}`);
// A definition's target on a line of its own, after the definition's line.
const DEFINITION_TARGET_RE = new RegExp(String.raw`^[ \t]*(?=(<.*|\S+))\1[ \t]*${TITLE}[ \t]*$`);
// A reference link or image: [text][label], or [label][] for short.
const REFERENCE_LINK_RE = /(!?)\[([^[\]\n]*)\]\[([^[\]\n]*)\]/g;
const HTML_COMMENT_RE = /<!--[\s\S]*?(?:-->|$)/g;
const HTML_TAG_RE = /<\/?[A-Za-z][^>\n]*>/g;
// Group 2 is the heading's text; its trailing spaces and #s are stripped in
// headingText, not in the pattern.
const HEADING_RE = /^(#{1,6})[ \t]+(.*)$/s;
const THEMATIC_BREAK_RE = /^[ \t]*(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$/;
const FENCE_RE = /^[ \t]*(?:```|~~~)/;
// A fence's marker: a code block closes only on the same character, at least
// as many times, with nothing after it.
const FENCE_MARK_RE = /^[ \t]*(`{3,}|~{3,})/;
const TABLE_RULE_RE = /^[ \t]*\|?[ \t]*:?-{3,}/;
const TABLE_ROW_RE = /^[ \t]*\|(.*)\|[ \t]*$/s;
// u/name and /u/name notify that redditor, also in _emphasis_, and /u/name
// is broken even inside a path. Reddit has no mass mention.
const MENTION_RE = /(\/u|(?<![\p{L}\p{N}/])u)\/(?=[A-Za-z0-9_-])/giu;
const INVISIBLE_RE = /(?!\n)[\p{Cc}\p{Cf}\p{Co}\p{Cs}]/gu;

export function linkAllowed(url: string): boolean {
  if (COMPARE_LINK.test(url)) return true;
  if (REFUSED_IN_LINKS.test(url)) return false;
  return ALLOWED_LINKS.some((shape) => shape.test(url));
}

function linkHost(url: string): string {
  try {
    return new URL(url).hostname;
  } catch {
    return "";
  }
}

// Whether a link's visible text names a URL or a domain other than its
// target's.
function misleading(text: string, url: string): boolean {
  if (text.includes("://")) return true;
  const host = linkHost(url).toLowerCase();
  return [...text.matchAll(DOMAIN_RE)].some((match) => match[1].toLowerCase() !== host);
}

export function breakMentions(text: string): string {
  return text.replace(MENTION_RE, `$1${ZWSP}/`);
}

// Drops control, format (bidirectional overrides, zero-width) and private
// characters, keeping line breaks. Tabs become spaces.
function stripInvisible(text: string): string {
  return text.replace(/\t/g, " ").replace(INVISIBLE_RE, "");
}

// Holds the links the renderer keeps, so the rest of the text can be cleaned
// without touching them and the output can be checked against them.
class Links {
  readonly segments: string[] = [];
  readonly removed: string[] = [];

  keep(segment: string): string {
    this.segments.push(segment);
    return `\x00${this.segments.length - 1}\x00`;
  }

  restore(text: string): string {
    return text.replace(/\x00([0-9]+)\x00/g, (_, index: string) => this.segments[Number(index)]);
  }
}

function replaceLinks(text: string, links: Links): string {
  const one = (_: string, rawLabel: string, rawUrl: string): string => {
    const label = rawLabel.trim().replace(/[[\]()]/g, "");
    const url = rawUrl.trim();
    if (!label || label.includes("://")) {
      // Reddit would link a URL left in the visible text.
      links.removed.push(url || label);
      return "";
    }
    if (linkAllowed(url) && !misleading(label, url)) return links.keep(`[${breakMentions(label)}](${url})`);
    links.removed.push(url);
    return label;
  };
  for (let pass = 0; pass < 5; pass++) {
    // nested brackets: the inner link first, then the outer
    const replaced = text.replace(LINK_RE, one);
    if (replaced === text) break;
    text = replaced;
  }
  return text;
}

function replaceBareUrls(text: string, links: Links): string {
  const one = (match: string): string => {
    let url = match;
    let trail = "";
    while (url && ".,;:!?'\"".includes(url[url.length - 1])) {
      trail = url[url.length - 1] + trail;
      url = url.slice(0, -1);
    }
    if (linkAllowed(url)) return links.keep(url) + trail;
    links.removed.push(url);
    return trail;
  };
  return text.replace(BARE_URL_RE, one).replace(BARE_WWW_RE, one);
}

// How Markdown matches reference labels: any case, runs of space as one.
function referenceLabel(label: string): string {
  return label.trim().replace(/\s+/g, " ").toLowerCase();
}

function plainTableRow(line: string): string | null {
  if (TABLE_RULE_RE.test(line) && [...line.trim()].every((char) => "|:- ".includes(char))) return null;
  const row = TABLE_ROW_RE.exec(line);
  if (!row) return line;
  return row[1]
    .split("|")
    .map((cell) => cell.trim())
    .filter(Boolean)
    .join(" — ");
}

// A Highlights section as Reddit Markdown: bullets and emphasis pass through;
// headings become bold lines; HTML, images, tables and code fences become
// plain text; links are kept only when allowed. Reference links keep only
// their text, since their definitions are dropped.
export function convertSection(lines: string[]): { text: string; links: Links } {
  const links = new Links();
  let text = stripInvisible(lines.join("\n").replace(HTML_COMMENT_RE, ""));
  const points = Array.from(text);
  if (points.length > SECTION_CHARS) {
    text = points.slice(0, SECTION_CHARS).join("");
    const lineBreak = text.lastIndexOf("\n");
    if (lineBreak > 0) text = text.slice(0, lineBreak); // a whole line, so the cut never splits a link
  }
  const kept: string[] = [];
  const definitions = new Set<string>();
  let targetNext = false;
  for (const line of text.split("\n")) {
    if (targetNext && DEFINITION_TARGET_RE.test(line)) {
      targetNext = false;
      links.removed.push(line.trim());
      continue;
    }
    targetNext = false;
    if (FENCE_RE.test(line)) continue;
    const definition = REFERENCE_DEF_RE.exec(line) ?? REFERENCE_DEF_END_RE.exec(line);
    if (definition?.groups) {
      if (definition.groups.label !== undefined) definitions.add(referenceLabel(definition.groups.label));
      targetNext = !definition.groups.target;
      links.removed.push(line.trim());
      continue;
    }
    const plain = plainTableRow(line);
    if (plain === null) continue;
    const heading = HEADING_RE.exec(plain);
    if (heading) {
      // Reddit runs lines together unless a blank line parts them, so the
      // bold line gets one on each side.
      const name = headingText(heading);
      kept.push("", name ? `**${name}**` : "", "");
      continue;
    }
    kept.push(plain);
  }
  text = kept.join("\n");
  text = text.replace(IMAGE_RE, "");
  text = text.replace(REFERENCE_LINK_RE, (link: string, image: string, label: string, ref: string) =>
    definitions.has(referenceLabel(ref || label)) ? (image ? "" : label) : link,
  );
  text = text.replace(AUTOLINK_RE, (_, url: string) => url);
  // Until nothing changes: taking out one tag can join the text around it
  // into another, as in <<b>script>.
  let previous: string;
  do {
    previous = text;
    text = text.replace(HTML_TAG_RE, "");
  } while (text !== previous);
  text = replaceLinks(text, links);
  text = replaceBareUrls(text, links);
  text = breakMentions(text);
  text = links.restore(text);
  return { text: tidy(text), links };
}

function tidy(text: string): string {
  return text
    .split("\n")
    .map((line) => line.trimEnd())
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

// Whether an HTML comment is still open at the end of `line`.
function commentOpenAfter(line: string, openBefore: boolean): boolean {
  let position = 0;
  let inside = openBefore;
  for (;;) {
    if (inside) {
      const end = line.indexOf("-->", position);
      if (end < 0) return true;
      inside = false;
      position = end + 3;
    } else {
      const start = line.indexOf("<!--", position);
      if (start < 0) return false;
      inside = true;
      position = start + 4;
    }
  }
}

// For each line, whether it is a code fence, inside one, or inside an HTML
// comment. Such a line never starts or ends a section.
function hiddenLines(lines: string[]): boolean[] {
  const hidden: boolean[] = [];
  let fence: string | null = null; // the open code block's marker, such as "```" or "~~~~"
  let commented = false;
  for (const line of lines) {
    const mark = FENCE_MARK_RE.exec(line);
    if (commented) {
      hidden.push(true);
      commented = commentOpenAfter(line, true);
    } else if (fence !== null) {
      hidden.push(true);
      if (mark && mark[1][0] === fence[0] && mark[1].length >= fence.length && !line.slice(mark[0].length).trim()) {
        fence = null;
      }
    } else if (mark) {
      fence = mark[1];
      hidden.push(true);
    } else {
      hidden.push(false);
      commented = commentOpenAfter(line, false);
    }
  }
  return hidden;
}

function headingText(match: RegExpExecArray): string {
  // A loop, not a regex: /[ \t#]+$/ takes seconds on a long run of #s.
  const text = match[2];
  let end = text.length;
  while (end > 0 && " \t#".includes(text[end - 1])) end--;
  return text.slice(0, end).trim();
}

export interface Heading {
  index: number;
  level: number;
  text: string;
}

// Each ATX heading outside code fences and HTML comments.
export function headings(lines: string[]): Heading[] {
  const hidden = hiddenLines(lines);
  const found: Heading[] = [];
  lines.forEach((line, index) => {
    const match = hidden[index] ? null : HEADING_RE.exec(line);
    if (match) found.push({ index, level: match[1].length, text: headingText(match) });
  });
  return found;
}

// The lines after heading `start`, up to the next heading of level
// `stopLevel` or higher, or a thematic break, outside code fences and HTML
// comments.
export function sectionAfter(lines: string[], start: number, stopLevel: number): string[] {
  const hidden = hiddenLines(lines);
  // A comment the heading line leaves open hides the lines after it, so the
  // body starts with that opening and the comment is stripped with them.
  const body = commentOpenAfter(lines[start], false) ? ["<!--"] : [];
  for (let index = start + 1; index < lines.length; index++) {
    const line = lines[index];
    if (!hidden[index]) {
      const match = HEADING_RE.exec(line);
      if ((match && match[1].length <= stopLevel) || THEMATIC_BREAK_RE.test(line)) break;
    }
    body.push(line);
  }
  return body;
}

// Whole bullets (and paragraphs) from the top that fit in `budget`
// characters, and whether any were left out. Empty when not even the first
// one fits.
function blocksWithin(text: string, budget: number): { text: string; cut: boolean } {
  if (text.length <= budget) return { text, cut: false };
  // A block is one unindented line (a bullet or a paragraph line) with the
  // indented and blank lines after it, so a bullet is never cut in half.
  const blocks: string[] = [];
  for (const line of text.split("\n")) {
    if (!blocks.length || (line.trim() && !line.startsWith(" ") && !line.startsWith("\t"))) blocks.push(line);
    else blocks[blocks.length - 1] += `\n${line}`;
  }
  const kept: string[] = [];
  let length = -1; // of kept.join("\n")
  for (const block of blocks) {
    if (length + 1 + block.length > budget) break;
    kept.push(block);
    length += 1 + block.length;
  }
  return { text: tidy(kept.join("\n")), cut: true };
}

// Every `://` and `](` left in the final text belongs to a link the renderer
// kept, and no reference link or definition, bare www. link or mention is
// left whole. This is checked on the output, not trusted from the input.
function outputIsClean(text: string, links: Links): boolean {
  let rest = text;
  for (const segment of [...new Set(links.segments)].sort((a, b) => b.length - a.length)) {
    rest = rest.split(segment).join("\x00");
  }
  return (
    !rest.includes("://") &&
    !rest.includes("](") &&
    !rest.includes("][") &&
    !new RegExp(REFERENCE_DEF_RE.source, "m").test(rest) &&
    !new RegExp(REFERENCE_DEF_END_RE.source, "m").test(rest) &&
    !new RegExp(BARE_WWW_RE.source, "iu").test(rest) &&
    !new RegExp(MENTION_RE.source, "iu").test(rest)
  );
}

// --- The post ----------------------------------------------------------------

export interface RenderOptions {
  // The repository the release notes link points into.
  repository: string;
  // The moderators' footer, as posted.
  footer: string;
}

export interface Rendered {
  title: string;
  body: string;
  // The highlights as the post shows them; "" when there are none.
  highlights: string;
  // A hash of what the post takes from the notes and the tag. The footer is
  // left out, so a new footer reaches a post with its next edit.
  digest: string;
  // The notes have a Highlights heading, usable or not.
  found: boolean;
  removed: string[];
}

// The body: the highlights, the breaking-change line, the notes link, the
// footer and the automatic line. With no highlights, the link onwards only.
// Only `highlights` comes from the notes.
function bodyText(url: string, highlights: string, breaking: boolean, cut: boolean, footer: string): string {
  const parts = highlights
    ? [highlights, ...(breaking ? [BREAKING_LINE] : []), `[${cut ? MORE_NOTES : FULL_NOTES}](${url})`]
    : [`[${FULL_NOTES}](${url})`];
  if (footer) parts.push(footer);
  parts.push(AUTOMATIC_LINE);
  return parts.join("\n\n");
}

export function render(tag: string, notes: string | null | undefined, options: RenderOptions): Rendered {
  const title = titleOf(tag);
  const url = `https://github.com/${options.repository}/releases/tag/${tag}`;
  // The moderators' footer goes in only if a post with no highlights fits it.
  const footerFits = bodyText(url, "", false, false, options.footer.trim()).length <= BODY_LIMIT;
  const footer = footerFits ? options.footer.trim() : "";
  const lines = (notes ?? "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
  const found = headings(lines);
  const breaking = found.some(({ level, text }) => (level === 2 || level === 3) && text.toLowerCase().includes("breaking"));
  let highlights = "";
  let cut = false;
  let links = new Links();

  // The highlights come from this section only. Without it there are no
  // highlights, and a release without them is never posted.
  const start = found.find(({ level, text }) => level === 2 && text.toLowerCase().includes("highlights"));
  if (start) {
    ({ text: highlights, links } = convertSection(sectionAfter(lines, start.index, 2)));
    if (highlights) {
      // The rest of the body at its longest: the "more" link.
      const rest = bodyText(url, "x", breaking, true, footer).length - 1;
      ({ text: highlights, cut } = blocksWithin(highlights, BODY_LIMIT - rest));
      if (!highlights) links.removed.push("the whole highlights text: its first item is too long for the post");
    }
  }

  if (highlights && !outputIsClean(highlights, links)) {
    links.removed.push("the whole highlights text: a link or a mention could not be checked");
    highlights = "";
  }

  let body = bodyText(url, highlights, breaking, cut, footer);
  if (highlights && body.length > BODY_LIMIT) {
    links.removed.push("the whole highlights text: too long for the post");
    highlights = "";
    cut = false;
    body = bodyText(url, "", breaking, false, footer);
  }
  if (!footerFits) links.removed.push("the footer: too long for the post");
  const digest = createHash("sha256")
    .update(JSON.stringify({ v: 1, title, notes: bodyText(url, highlights, breaking, cut, "") }))
    .digest("hex");
  return { title, body, highlights, digest, found: start !== undefined, removed: links.removed };
}
