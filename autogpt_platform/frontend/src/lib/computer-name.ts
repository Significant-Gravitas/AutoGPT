// The name a computer gives itself when its AutoGPT app asks to be connected
// (local_executor's auth.py puts it in the approval page's address, the same
// label it sends in HELLO). It is the asker's word, not AutoGPT's: anyone can
// make such an address with any name in it.

export const COMPUTER_NAME_PARAM = "computer_name";
export const COMPUTER_NAME_COOKIE = "agpt_computer_name";
export const APPROVAL_PAGE_PATH = "/auth/authorize";
// Twice the five minutes the program waits for a sign-in's answer
// (local_executor's auth.py), so the name outlives any sign-in still under
// way, the detour to sign in included.
export const COMPUTER_NAME_COOKIE_MAX_AGE_SECONDS = 600;

// The rule for a name, below, has a second copy that must say the same:
// local_executor's computer_name.py, by which the program leaves a name the
// page would not show out of the address. The page decides, and checks again
// what it is given. __tests__/computer-name-samples.json holds the two to the
// same answers.

// HELLO's own bound for a computer's label (local_executor's protocol.py).
const LONGEST_NAME = 128;
// A control, a format character (the direction marks and overrides, the
// zero-width ones), a private-use or unassigned code point, half a surrogate
// pair, anything else that shows as nothing, a line or paragraph break,
// every space but the plain one, and the mark left where bytes could not be
// read as text.
const NOT_PLAIN =
  /[\p{C}\p{Default_Ignorable_Code_Point}\p{Zl}\p{Zp}\uFFFD]|(?! )\p{Zs}/u;
// The page writes the name between quotation marks. A mark in the name that
// could pass for the closing one would let what follows it read as the
// page's own words. So a name has none of Unicode's quotation marks but an
// apostrophe, which many names have ("Nick's MacBook Pro"), and none of the
// marks below, each by its code point.
// The double, triple and quadruple prime, and the reversed double prime.
const DOUBLE_PRIMES = [0x2033, 0x2034, 0x2057, 0x2036];
// The Hebrew gershayim and the ditto mark.
const DITTO_MARKS = [0x05f4, 0x3003];
// The heavy ornament quotation marks.
const ORNAMENT_QUOTES = [0x275d, 0x275e];
// The modifier letters double prime and double apostrophe, and the double
// acute accent.
const DOUBLE_MODIFIERS = [0x02ba, 0x02ee, 0x02dd];
// One of these reads as an apostrophe and two side by side as a quotation
// mark: the two apostrophes, the prime and the reversed prime, the modifier
// letters prime and apostrophe, the grave and the acute accent.
const APOSTROPHE_LIKE = [
  0x27, 0x2019, 0x2032, 0x2035, 0x02b9, 0x02bc, 0x60, 0xb4,
];
// The straight apostrophe and the typographic one.
const APOSTROPHES = [0x27, 0x2019];
const ENDS_THE_QUOTE = new RegExp(
  `(?![${classOf(APOSTROPHES)}])\\p{Quotation_Mark}` +
    `|[${classOf([...DOUBLE_PRIMES, ...DITTO_MARKS, ...ORNAMENT_QUOTES, ...DOUBLE_MODIFIERS])}]` +
    `|[${classOf(APOSTROPHE_LIKE)}]{2}`,
  "u",
);
// What a name is written with: letters of any script and the marks that
// belong to them, digits, the plain space, an apostrophe, and - _ . ( ) & + , #
// A tick, a padlock, an arrow or a picture is none of these, and neither is
// the punctuation of a sentence or of markup. (A mark that encloses, a circle
// or a keycap, belongs to no letter.)
const NAME_MARKS = Array.from(" -_.()&+,#", (mark) => mark.charCodeAt(0));
const NOT_OF_A_NAME = new RegExp(
  `[^\\p{L}\\p{Mn}\\p{Mc}\\p{Nd}${classOf([...NAME_MARKS, ...APOSTROPHES])}]`,
  "u",
);
// An ordinary name is whole in this many characters: "DESKTOP-4F7K2Q9" is
// 15, "Nicholas's MacBook Pro (2)" 26, "Christophers-MacBook-Pro-2.local" 32.
// Past it there is room for a message, so the page writes no more.
const LONGEST_SHOWN = 32;

/**
 * The name as the approval page may show it, or null: at most 128 characters,
 * each of them one a name is written with, in which nothing is hidden,
 * nothing changes the order of what is shown and nothing ends the quotation
 * marks it is written in. Any other name is not shown at all, and is not
 * cleaned up: the page is then the one a computer that sends no name gets.
 */
export function plainComputerName(given: unknown) {
  if (typeof given !== "string") return null;
  // A character is two units at most, so nothing this long is a name, and
  // nothing of it is read.
  if (given.length > 2 * LONGEST_NAME) return null;
  const name = given.trim();
  if (!name || NOT_PLAIN.test(name) || ENDS_THE_QUOTE.test(name)) return null;
  if (NOT_OF_A_NAME.test(name)) return null;
  return Array.from(name).length <= LONGEST_NAME ? name : null;
}

// Code points, as a regular expression's character class holds them.
function classOf(codePoints: number[]) {
  return codePoints.map((code) => `\\u{${code.toString(16)}}`).join("");
}

/**
 * The name as the page writes it: whole up to 32 characters, and the first 31
 * of a longer one with an ellipsis. Nothing on the page holds the rest, for a
 * reader of any kind.
 */
export function computerNameAsShown(name: string) {
  const characters = Array.from(name);
  if (characters.length <= LONGEST_SHOWN) return name;
  return `${characters
    .slice(0, LONGEST_SHOWN - 1)
    .join("")
    .trimEnd()}\u2026`;
}

/**
 * What the cookie holds: the name, and the request it came with. The PKCE
 * challenge says which request that was, is made anew for every sign-in and
 * is public, so the cookie holds nothing an address must keep to itself.
 */
export function computerNameCookieValue(codeChallenge: string, name: string) {
  return JSON.stringify({ for: codeChallenge, name });
}

/**
 * The name that came with the request for `codeChallenge`, read from
 * `document.cookie`. Another request's name is nobody's here, and whatever
 * a cookie holds is checked again: a page can't know who wrote it. A sibling
 * site can write one of the same name, so each is looked at.
 */
export function computerNameFor(codeChallenge: string | null, cookies: string) {
  if (!codeChallenge) return null;
  for (const cookie of cookies.split(";")) {
    const separator = cookie.indexOf("=");
    if (cookie.slice(0, separator).trim() !== COMPUTER_NAME_COOKIE) continue;
    const name = nameKeptFor(codeChallenge, cookie.slice(separator + 1).trim());
    if (name) return name;
  }
  return null;
}

// Anything but the record computerNameCookieValue writes throws here or
// names nobody.
function nameKeptFor(codeChallenge: string, value: string) {
  try {
    const kept: unknown = JSON.parse(decodeURIComponent(value));
    const { for: request, name } = kept as { for?: unknown; name?: unknown };
    return request === codeChallenge ? plainComputerName(name) : null;
  } catch {
    return null;
  }
}
