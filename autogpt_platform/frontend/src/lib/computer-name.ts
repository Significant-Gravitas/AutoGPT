// The name a computer gives itself when its AutoGPT app asks to be connected
// (local_executor's auth.py puts it in the approval page's address, the same
// label it sends in HELLO). It is the asker's word, not AutoGPT's: anyone can
// make such an address with any name in it.

export const COMPUTER_NAME_PARAM = "computer_name";
export const COMPUTER_NAME_COOKIE = "agpt_computer_name";
export const APPROVAL_PAGE_PATH = "/auth/authorize";
// A sign-in waits five minutes for its answer (local_executor's auth.py).
export const COMPUTER_NAME_COOKIE_MAX_AGE_SECONDS = 600;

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
// page's own words: any quotation mark but an apostrophe, which many names
// have ("Nick's MacBook Pro"), a double prime or its like, and two
// apostrophes side by side.
const ENDS_THE_QUOTE =
  /(?!['\u2019])\p{Quotation_Mark}|[\u2033\u2034\u2036\u2057\u02BA\u02DD\u02EE\u05F4\u3003\u275D\u275E]|['\u2019\u2032\u2035\u02B9\u02BC\u0060\u00B4]{2}/u;
// An ordinary name is whole in this many characters: "DESKTOP-4F7K2Q9" is
// 15, "Nicholas's MacBook Pro (2)" 26, "Christophers-MacBook-Pro-2.local" 32.
// Past it there is room for a message, so the page writes no more.
const LONGEST_SHOWN = 32;

/**
 * The name as the approval page may show it, or null: at most 128 characters
 * of text in which nothing is hidden, nothing changes the order of what is
 * shown and nothing ends the quotation marks it is written in. Any other name
 * is not shown at all, and is not cleaned up: the page is then the one a
 * computer that sends no name gets.
 */
export function plainComputerName(given: unknown) {
  if (typeof given !== "string") return null;
  const name = given.trim();
  if (!name || NOT_PLAIN.test(name) || ENDS_THE_QUOTE.test(name)) return null;
  return Array.from(name).length <= LONGEST_NAME ? name : null;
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
