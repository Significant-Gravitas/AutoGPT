const INTEGER_TEXT = /^-?\d+$/;

/** True for integer text a JS number can't hold exactly. */
export function isUnsafeIntegerText(text: string): boolean {
  return INTEGER_TEXT.test(text) && !Number.isSafeInteger(Number(text));
}

/**
 * Parses integer field text. Integers beyond Number.MAX_SAFE_INTEGER stay as
 * their digit string so no digits are lost; the backend converts it to int.
 */
export function parseIntegerInput(text: string): number | string | undefined {
  const value = parseNumberInput(text);
  return typeof value === "number" ? Math.trunc(value) : value;
}

/**
 * Parses number field text as `parseIntegerInput` does, keeping a fraction:
 * integer text a JS number can't hold stays its exact digit string, other
 * text is the number it reads as, and text that reads as no number, such as
 * an emptied field's, is undefined.
 */
export function parseNumberInput(text: string): number | string | undefined {
  const trimmed = text.trim();
  if (trimmed === "") return undefined;
  if (isUnsafeIntegerText(trimmed)) return trimmed;
  const n = Number(trimmed);
  return Number.isFinite(n) ? n : undefined;
}
