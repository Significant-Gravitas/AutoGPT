import { usesSecureCookies } from "@/lib/auth/base-url";
import {
  APPROVAL_PAGE_PATH,
  COMPUTER_NAME_COOKIE,
  COMPUTER_NAME_COOKIE_MAX_AGE_SECONDS,
  COMPUTER_NAME_PARAM,
  computerNameCookieValue,
  plainComputerName,
} from "@/lib/computer-name";
import { NextResponse, type NextRequest } from "next/server";

// PKCE's own bound for a challenge (RFC 7636): what the cookie holds beside
// the name is no longer than this.
const LONGEST_CHALLENGE = 128;

/**
 * A computer's name is often its owner's ("Nicks-MacBook-Pro"), and a page's
 * address is what analytics records of it. So the name leaves the address
 * before the page loads: the browser is sent to the same address without it,
 * ahead of the sign-in check, which would carry the whole address on in
 * `next`. The name waits in a cookie only the approval page is given, for the
 * one request it came with.
 *
 * Returns nothing for any other request.
 */
export function takeComputerNameOutOfAddress(request: NextRequest) {
  if (request.nextUrl.pathname !== APPROVAL_PAGE_PATH) return null;
  // A plain URL, as the canonical redirect makes one.
  const url = new URL(request.nextUrl.href);
  const given = url.searchParams.getAll(COMPUTER_NAME_PARAM);
  if (given.length === 0) return null;
  url.searchParams.delete(COMPUTER_NAME_PARAM);

  const response = NextResponse.redirect(url, 307);
  const name = given.length === 1 ? plainComputerName(given[0]) : null;
  const codeChallenge = url.searchParams.get("code_challenge");
  if (name && codeChallenge && codeChallenge.length <= LONGEST_CHALLENGE) {
    response.cookies.set({
      name: COMPUTER_NAME_COOKIE,
      value: computerNameCookieValue(codeChallenge, name),
      path: APPROVAL_PAGE_PATH,
      maxAge: COMPUTER_NAME_COOKIE_MAX_AGE_SECONDS,
      sameSite: "lax",
      secure: usesSecureCookies(),
    });
  } else {
    // A name the page would not show names no computer: an earlier request's
    // must not stand in for it.
    response.cookies.set({
      name: COMPUTER_NAME_COOKIE,
      value: "",
      path: APPROVAL_PAGE_PATH,
      maxAge: 0,
    });
  }
  return response;
}
