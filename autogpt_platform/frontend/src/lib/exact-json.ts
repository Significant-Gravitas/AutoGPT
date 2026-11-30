import { isUnsafeIntegerText } from "./integer-input";

/**
 * JSON.parse, except that an integer a JavaScript number would change keeps
 * its exact digits as a string. That is the form integer fields send (see
 * `parseIntegerInput`), which the backend turns back into an int; a number
 * would round it, and saving the value would write the rounded number back.
 * An integer a number holds exactly, even past Number.MAX_SAFE_INTEGER
 * (2^53, 10^18), stays a number, so it round-trips as it always did. Decimals
 * are numbers, and text that isn't JSON throws, as with JSON.parse.
 *
 * So a field the API schema calls a number can arrive as a digit string:
 * code that does arithmetic on a run's values must not assume a number.
 */
export function parseExactJSON(text: string): unknown {
  return JSON.parse(
    SIXTEEN_DIGIT_RUN.test(text) ? quoteUnsafeIntegers(text) : text,
  );
}

// Every integer of 15 digits or fewer is safe, and a run after a decimal
// point is a fraction, so text without a run like this parses as it is.
const SIXTEEN_DIGIT_RUN = /(?:^|[^\d.])\d{16}/;

// JSON.parse's reviver can read a number's source text, but not in every
// browser the app supports (Chrome 109, UC Browser 15.5), and in V8 it made
// parsing a 2 MB run several times slower than quoting the integers first.
function quoteUnsafeIntegers(text: string): string {
  let quoted = "";
  let copied = 0;
  let i = 0;
  while (i < text.length) {
    const code = text.charCodeAt(i);
    if (code === QUOTE) {
      i = endOfString(text, i);
    } else if (code === MINUS || isDigit(code)) {
      const start = i;
      while (i < text.length && isNumberCharacter(text.charCodeAt(i))) i++;
      const token = text.slice(start, i);
      if (isUnsafeIntegerToken(token) && !isKey(text, i)) {
        quoted += `${text.slice(copied, start)}"${token}"`;
        copied = i;
      }
    } else {
      i++;
    }
  }
  return copied === 0 ? text : quoted + text.slice(copied);
}

const QUOTE = 0x22;
const BACKSLASH = 0x5c;
const MINUS = 0x2d;
const COLON = 0x3a;
const JSON_WHITESPACE = new Set([0x20, 0x09, 0x0a, 0x0d]);

// The index after the string that opens at `start`; an escaped quote is one
// with an odd number of backslashes before it.
function endOfString(text: string, start: number): number {
  let from = start + 1;
  for (;;) {
    const quote = text.indexOf('"', from);
    if (quote === -1) return text.length;
    let backslashes = 0;
    while (text.charCodeAt(quote - 1 - backslashes) === BACKSLASH) {
      backslashes++;
    }
    if (backslashes % 2 === 0) return quote + 1;
    from = quote + 1;
  }
}

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

// The characters of a JSON number: digits, sign, decimal point, exponent.
function isNumberCharacter(code: number): boolean {
  return (
    isDigit(code) ||
    code === MINUS ||
    code === 0x2b ||
    code === 0x2e ||
    code === 0x65 ||
    code === 0x45
  );
}

// A JSON integer has no leading zero, so one with a leading zero is left as
// it is and fails to parse, as it would without the quotes. Only an integer
// whose digits a number changes is quoted: one it holds exactly would turn
// from a number into a string for nothing, and a value saved or approved
// unchanged must reach the backend as the same JSON it came as.
function isUnsafeIntegerToken(token: string): boolean {
  return (
    /^-?[1-9]/.test(token) &&
    isUnsafeIntegerText(token) &&
    String(Number(token)) !== token
  );
}

// A number can't be a key. Quoted, one would be, so it is left as it is and
// the text fails to parse, as it would without the quotes.
function isKey(text: string, end: number): boolean {
  let i = end;
  while (JSON_WHITESPACE.has(text.charCodeAt(i))) i++;
  return text.charCodeAt(i) === COLON;
}
