// Text reads as markdown when it uses two different markdown features, so one
// stray `*` or `_` in plain text doesn't count.
export function looksLikeMarkdown(text: string): boolean {
  let matchCount = 0;
  for (const found of features) {
    if (found(text)) {
      matchCount++;
      if (matchCount >= 2) return true;
    }
  }
  return false;
}

// Emphasis, links and images are found by the scans below rather than by
// patterns: a pattern rereads the rest of the line from every `*`, `_` or `[`,
// several seconds for a long line of them.
const features: ((text: string) => boolean)[] = [
  matches(/```[\s\S]*?```/u), // Fenced code blocks (check first)
  matches(/^#{1,6}\s+\S+/gmu), // ATX headers (require content)
  matches(/\*\*[^*\n]+?\*\*/u), // **bold**
  matches(/__(?!_)[^_\n]+?__(?!_)/u), // __bold__ (avoid ___/snake_case_)
  (text) => hasEmphasis(text, "*"), // *italic* (try to avoid **)
  (text) => hasEmphasis(text, "_"), // _italic_ with guards
  (text) => hasLink(text, "["), // Links with optional title (simple)
  (text) => hasLink(text, "!["), // Images with optional title (simple)
  matches(/`[^`\n]+`/u), // Inline code
  // [^\S\n\r\u2028\u2029] is whitespace other than a line break: an indent stays on its line.
  matches(/^(?:[^\S\n\r\u2028\u2029]*[-*+]\s+\S.*)(?:\n\s*[-*+]\s+\S.*)+$/gmu), // UL list (≥2 items)
  matches(/^(?:[^\S\n\r\u2028\u2029]*\d+\.\s+\S.*)(?:\n\s*\d+\.\s+\S.*)+$/gmu), // OL list (≥2 items)
  matches(/^>\s+\S.*/gm), // Blockquotes
  matches(/^\|[^|\n]+(\|[^|\n]+)+\|\s*$/gm), // Table row (at least two cells)
  matches(/^[^\S\n\r\u2028\u2029]*\|(?:\s*:?[-=]{3,}\s*\|)+\s*$/gm), // Table separator row
  matches(/\$\$[\s\S]+?\$\$/u), // Display math
  matches(/(?<!\\)(?<!\w)\$[^$\n]+?\$(?!\w)/u), // Inline math: avoid prices/ids
];

function matches(pattern: RegExp) {
  return (text: string) => {
    // Some patterns are global, which makes `test` resume where the last call
    // stopped; each text is read from its start.
    pattern.lastIndex = 0;
    return pattern.test(text);
  };
}

// `*words*` or `_words_` where the pattern
// /(?<!\*)\*(?!\*)(?:[^*\n]|(?<=\\)\*)+?(?<!\\)\*(?!\*)/ would find it. The
// words after an opening mark end at the first line break or unescaped mark,
// which every opening mark before that point shares, so each end is found once.
function hasEmphasis(text: string, mark: string): boolean {
  let end = 0;
  let open = text.indexOf(mark);
  while (open !== -1) {
    if (text[open - 1] !== mark && text[open + 1] !== mark) {
      if (end <= open) end = emphasisEnd(text, mark, open + 1);
      if (text[end] === mark && text[end + 1] !== mark) return true;
    }
    open = text.indexOf(mark, open + 1);
  }
  return false;
}

function emphasisEnd(text: string, mark: string, from: number): number {
  let at = from;
  while (
    at < text.length &&
    text[at] !== "\n" &&
    (text[at] !== mark || text[at - 1] === "\\")
  ) {
    at++;
  }
  return at;
}

const ADDRESS = /[^)\s]*/y;
const TITLE = /\s+"[^"]*"\)/y;

// `[words](address)`, or `![words](address)` for an image, with an optional
// "title", where /\[[^\]\n]+\]\([^)\s]+(?:\s+"[^"]*")?\)/ (or
// /!\[[^\]\n]*\]\(…/) would find it. Read from each `](`: the words back to
// the previous `]` or line break, and the address, which every `](` inside it
// shares, so it and the title after it are read once.
function hasLink(text: string, opener: "[" | "!["): boolean {
  let addressEnd = 0;
  let checkedEnd = -1;
  let close = text.indexOf("](");
  while (close !== -1) {
    const address = close + 2;
    if (hasWords(text, close, opener)) {
      if (addressEnd < address) {
        ADDRESS.lastIndex = address;
        ADDRESS.test(text);
        addressEnd = ADDRESS.lastIndex;
      }
      if (addressEnd > address && addressEnd !== checkedEnd) {
        if (text[addressEnd] === ")") return true;
        TITLE.lastIndex = addressEnd;
        if (TITLE.test(text)) return true;
        checkedEnd = addressEnd;
      }
    }
    close = text.indexOf("](", close + 1);
  }
  return false;
}

// Whether `[` (or `![`) opens words that end at the `]` at `close`, on its
// line and with no `]` between: at least one character for a link, any number
// for an image.
function hasWords(text: string, close: number, opener: "[" | "!["): boolean {
  for (let at = close - 1; at >= 0; at--) {
    if (text[at] === "]" || text[at] === "\n") return false;
    if (text[at] !== "[") continue;
    if (opener === "![" ? text[at - 1] === "!" : at < close - 1) return true;
  }
  return false;
}
