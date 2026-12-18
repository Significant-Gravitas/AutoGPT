// A link's words, an image's alt text and an italic run are read up to 200
// characters, and a link's address up to 2,000. Unbounded, a long line of
// unclosed `[` or `\*` was rescanned from every one of them, about half a
// second for 26,000 characters.
const markdownPatterns = [
  /```[\s\S]*?```/u, // Fenced code blocks (check first)
  /^#{1,6}\s+\S+/gmu, // ATX headers (require content)
  /\*\*[^*\n]+?\*\*/u, // **bold**
  /__(?!_)[^_\n]+?__(?!_)/u, // __bold__ (avoid ___/snake_case_)
  /(?<!\*)\*(?!\*)(?:[^*\n]|(?<=\\)\*){1,200}?(?<!\\)\*(?!\*)/u, // *italic* (try to avoid **)
  /(?<!_)_(?!_)(?:[^_\n]|(?<=\\)_){1,200}?(?<!\\)_(?!_)/u, // _italic_ with guards
  /\[([^\]\n]{1,200})\]\(([^)\s]{1,2000})(?:\s+"[^"]*")?\)/u, // Links with optional title (simple)
  /!\[([^\]\n]{0,200})\]\(([^)\s]{1,2000})(?:\s+"[^"]*")?\)/u, // Images with optional title (simple)
  /`[^`\n]+`/u, // Inline code
  // [^\S\n\r\u2028\u2029] is whitespace other than a line break: an indent stays on its line.
  /^(?:[^\S\n\r\u2028\u2029]*[-*+]\s+\S.*)(?:\n\s*[-*+]\s+\S.*)+$/gmu, // UL list (≥2 items)
  /^(?:[^\S\n\r\u2028\u2029]*\d+\.\s+\S.*)(?:\n\s*\d+\.\s+\S.*)+$/gmu, // OL list (≥2 items)
  /^>\s+\S.*/gm, // Blockquotes
  /^\|[^|\n]+(\|[^|\n]+)+\|\s*$/gm, // Table row (at least two cells)
  /^[^\S\n\r\u2028\u2029]*\|(?:\s*:?[-=]{3,}\s*\|)+\s*$/gm, // Table separator row
  /\$\$[\s\S]+?\$\$/u, // Display math
  /(?<!\\)(?<!\w)\$[^$\n]+?\$(?!\w)/u, // Inline math: avoid prices/ids
];

// Text reads as markdown when it uses two different markdown features, so one
// stray `*` or `_` in plain text doesn't count.
export function looksLikeMarkdown(text: string): boolean {
  let matchCount = 0;
  for (const pattern of markdownPatterns) {
    // Some patterns are global, which makes `test` resume where the last call
    // stopped; each text is read from its start.
    pattern.lastIndex = 0;
    if (pattern.test(text)) {
      matchCount++;
      if (matchCount >= 2) return true;
    }
  }
  return false;
}
