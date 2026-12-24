/** The text as a markdown quote, each line marked with "> ". */
export function quoteText(text: string) {
  return text
    .trim()
    .split("\n")
    .map((line) => (line.trim() ? `> ${line}` : ">"))
    .join("\n");
}

/** `current` with the quote after it and a blank line to write below it. */
export function appendQuote(current: string, selection: string) {
  const quote = quoteText(selection);
  if (!quote) return current;
  const before = current.trimEnd();
  return before ? `${before}\n\n${quote}\n\n` : `${quote}\n\n`;
}

/** The part of `text` between the two ends of a selection, or all of it. */
export function selectedPart(text: string, selection: { start: number; end: number }) {
  const start = Math.min(selection.start, selection.end);
  const end = Math.max(selection.start, selection.end);
  const part = text.slice(start, end);
  return part.trim() ? part : text;
}
