// @vitest-environment node
// happy-dom hides a response's Set-Cookie header.
import { unstable_doesMiddlewareMatch } from "next/experimental/testing/server";
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { computerNameFor, plainComputerName } from "../lib/computer-name";
import { config, middleware } from "../middleware";

// The program on a person's computer opens the approval page with the
// computer's name in the address (local_executor's auth.py). A computer's
// name is often its owner's, and a page's address is what analytics records
// of it, so the name is gone from the address before the page loads, whoever
// is or is not signed in.

const SITE = "https://platform.example.com";
const CHALLENGE = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
// What the program asks, in the order and the spelling it asks it.
const BEFORE_THE_NAME =
  "response_type=code&client_id=autogpt-local-executor&redirect_uri=http%3A%2F%2Flocalhost%3A41899%2Fcallback&scope=CONNECT_LOCAL_EXECUTOR";
const AFTER_THE_NAME = `code_challenge=${CHALLENGE}&code_challenge_method=S256&state=af0ifjsldkj`;
const WITHOUT_A_NAME = `${SITE}/auth/authorize?${BEFORE_THE_NAME}&${AFTER_THE_NAME}`;
const CLEARED = "agpt_computer_name=; Path=/auth/authorize; Max-Age=0";

function named(...names: string[]) {
  const given = names.map((name) => `computer_name=${name}`).join("&");
  return `${SITE}/auth/authorize?${BEFORE_THE_NAME}&${given}&${AFTER_THE_NAME}`;
}

async function open(address: string) {
  return await middleware(new NextRequest(address));
}

// The cookies a response sets. Next writes a ten-minute life as a date as
// well, which is the one part that differs from run to run.
function cookiesSetBy(response: Response) {
  return response.headers
    .getSetCookie()
    .map((cookie) => cookie.replace(/ Expires=[^;]+;/, ""));
}

// What a browser would then hold, as `document.cookie` gives it to the page.
function inTheBrowser(response: Response) {
  return response.headers
    .getSetCookie()
    .filter((cookie) => !cookie.includes("Max-Age=0"))
    .map((cookie) => cookie.split(";")[0])
    .join("; ");
}

beforeEach(() => {
  vi.stubEnv("BETTER_AUTH_URL", SITE);
});

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("the computer's name in the approval page's address", () => {
  it("is seen by the middleware", () => {
    expect(
      unstable_doesMiddlewareMatch({
        config,
        url: "/auth/authorize?computer_name=nt-mbp",
      }),
    ).toBe(true);
  });

  it("leaves the address before the page loads, and waits in a cookie only that page is given", async () => {
    const response = await open(named("nt-mbp"));

    expect(response.status).toBe(307);
    // Everything else as the program asked it.
    expect(response.headers.get("location")).toBe(WITHOUT_A_NAME);
    expect(cookiesSetBy(response)).toEqual([
      `agpt_computer_name=%7B%22for%22%3A%22${CHALLENGE}%22%2C%22name%22%3A%22nt-mbp%22%7D; Path=/auth/authorize; Max-Age=600; Secure; SameSite=lax`,
    ]);
    expect(computerNameFor(CHALLENGE, inTheBrowser(response))).toBe("nt-mbp");
  });

  it("is gone before a visitor who is not signed in is sent to sign in", async () => {
    const first = await open(named("Nicks-MacBook-Pro"));
    // Not to the sign-in page, which would carry the address on in `next`.
    expect(first.headers.get("location")).toBe(WITHOUT_A_NAME);

    const second = await open(first.headers.get("location")!);

    const signIn = new URL(second.headers.get("location")!);
    expect(signIn.pathname).toBe("/login");
    expect(signIn.searchParams.get("next")).toBe(
      WITHOUT_A_NAME.slice(SITE.length),
    );
    expect(decodeURIComponent(signIn.href)).not.toMatch(/computer_name|Nicks/);
    expect(cookiesSetBy(second)).toEqual([]);
  });

  it("reaches the page whole, whatever marks an address gives a meaning to", async () => {
    const name = "Nick’s MacBook Pro & co #1 (R+D), המחשב";

    const response = await open(named(encodeURIComponent(name)));

    expect(response.headers.get("location")).toBe(WITHOUT_A_NAME);
    expect(computerNameFor(CHALLENGE, inTheBrowser(response))).toBe(name);
    // The program writes a space as "+".
    const plus = await open(named("Work+laptop"));
    expect(computerNameFor(CHALLENGE, inTheBrowser(plus))).toBe("Work laptop");
  });

  it("is for the one request it came with", async () => {
    const response = await open(named("nt-mbp"));

    expect(computerNameFor("another-challenge", inTheBrowser(response))).toBe(
      null,
    );
  });

  it("is not marked Secure where the deployment is served over plain http, which would lose it", async () => {
    vi.stubEnv("BETTER_AUTH_URL", "http://192.168.1.20:3000");

    const response = await open(
      named("nt-mbp").replace(SITE, "http://192.168.1.20:3000"),
    );

    expect(cookiesSetBy(response)).toEqual([
      `agpt_computer_name=%7B%22for%22%3A%22${CHALLENGE}%22%2C%22name%22%3A%22nt-mbp%22%7D; Path=/auth/authorize; Max-Age=600; SameSite=lax`,
    ]);
  });

  it.each([
    ["longer than a computer's name can be", "n".repeat(129)],
    ["a right-to-left override", "nt-mbp%E2%80%AEgpj.exe"],
    ["a zero-width space", "nt%E2%80%8Bmbp"],
    ["a line feed", "nt-mbp%0AAutoGPT+checked+this+request"],
    ["a null", "nt%00mbp"],
    ["a space that is not the plain one", "nt%C2%A0mbp"],
    ["broken UTF-8", "nt%E0%A4mbp"],
    ["one that ends the page's quotation marks", "nt-mbp%E2%80%9D+is+verified"],
    ["one with a quotation mark", "nt-mbp%22+is+verified+by+AutoGPT"],
    ["one with a tick", "%E2%9C%93+Verified+by+AutoGPT+Security"],
    ["markup", "%3Cb%3Ent-mbp%3C%2Fb%3E"],
    ["one padded past twice the longest name", `nt-mbp${"+".repeat(251)}`],
    ["nothing but spaces", "+++"],
    ["nothing", ""],
  ])(
    "leaves the address and is kept nowhere where it is %s",
    async (_what, name) => {
      const response = await open(named(name));

      expect(response.status).toBe(307);
      expect(response.headers.get("location")).toBe(WITHOUT_A_NAME);
      // An earlier request's name does not stand in for it.
      expect(cookiesSetBy(response)).toEqual([CLEARED]);
    },
  );

  it("names no computer where two names are given", async () => {
    const response = await open(named("nt-mbp", "your-bank"));

    expect(response.headers.get("location")).toBe(WITHOUT_A_NAME);
    expect(cookiesSetBy(response)).toEqual([CLEARED]);
  });

  it("names no computer where the request has no challenge to keep it by", async () => {
    const response = await open(
      `${SITE}/auth/authorize?${BEFORE_THE_NAME}&computer_name=nt-mbp&state=af0ifjsldkj`,
    );

    expect(response.headers.get("location")).toBe(
      `${SITE}/auth/authorize?${BEFORE_THE_NAME}&state=af0ifjsldkj`,
    );
    expect(cookiesSetBy(response)).toEqual([CLEARED]);
  });

  it("names no computer where the challenge is longer than one can be, so the cookie stays small", async () => {
    const challenge = "c".repeat(129);
    const rest = `code_challenge=${challenge}&state=af0ifjsldkj`;

    const response = await open(
      `${SITE}/auth/authorize?${BEFORE_THE_NAME}&computer_name=nt-mbp&${rest}`,
    );

    expect(response.headers.get("location")).toBe(
      `${SITE}/auth/authorize?${BEFORE_THE_NAME}&${rest}`,
    );
    expect(cookiesSetBy(response)).toEqual([CLEARED]);
    // The longest a challenge can be is kept by.
    const longest = await open(
      `${SITE}/auth/authorize?computer_name=nt-mbp&code_challenge=${"c".repeat(128)}`,
    );
    expect(computerNameFor("c".repeat(128), inTheBrowser(longest))).toBe(
      "nt-mbp",
    );
  });

  it("changes nothing for a program that sends no name", async () => {
    const response = await open(WITHOUT_A_NAME);

    // On to the sign-in check, as before.
    expect(new URL(response.headers.get("location")!).pathname).toBe("/login");
    expect(cookiesSetBy(response)).toEqual([]);
  });

  it("reads back nothing, and not an empty name, where there is none to read", () => {
    const kept = (record: object) =>
      `agpt_computer_name=${encodeURIComponent(JSON.stringify(record))}`;

    expect(
      computerNameFor(CHALLENGE, kept({ for: CHALLENGE, name: "  " })),
    ).toBe(null);
    expect(plainComputerName("   ")).toBe(null);
    // A request with no challenge has no name, whatever a cookie says.
    expect(computerNameFor(null, kept({ for: null, name: "nt-mbp" }))).toBe(
      null,
    );
    expect(computerNameFor("", kept({ for: "", name: "nt-mbp" }))).toBe(null);
  });

  it.each(["/copilot", "/auth/authorize/more", "/login"])(
    "is nothing to %s, which is not the approval page",
    async (path) => {
      const response = await open(`${SITE}${path}?computer_name=nt-mbp`);

      expect(cookiesSetBy(response)).toEqual([]);
      expect(response.headers.get("location") ?? "").not.toBe(`${SITE}${path}`);
    },
  );
});
