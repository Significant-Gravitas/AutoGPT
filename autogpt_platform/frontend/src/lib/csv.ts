const FORMULA_CHARS = new Set(["=", "+", "-", "@"]);
const PLAIN_NUMBER = /^-?\d+(\.\d+)?$/;

function isBlankOrControl(char: string) {
  const code = char.charCodeAt(0);
  return char.trim() === "" || code <= 0x1f || code === 0x7f;
}

function startsFormula(text: string) {
  if (text.startsWith("\t") || text.startsWith("\r")) return true;
  for (const char of text) {
    if (FORMULA_CHARS.has(char)) return true;
    if (!isBlankOrControl(char)) return false;
  }
  return false;
}

/**
 * Puts `'` in front of text a spreadsheet would run as a formula: text that
 * starts with `=`, `+`, `-` or `@` (also after spaces or control characters),
 * a tab or a carriage return. A plain number, negative ones too, is left as is
 * so number columns stay numbers.
 */
export function neutralizeCsvFormula(text: string): string {
  if (PLAIN_NUMBER.test(text)) return text;
  return startsFormula(text) ? `'${text}` : text;
}

/** One quoted CSV cell that a spreadsheet reads as text, never a formula. */
export function csvCell(value: unknown): string {
  const text = value == null ? "" : String(value);
  return `"${neutralizeCsvFormula(text).replace(/"/g, '""')}"`;
}
