import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import { getGetOauthGetOauthAppInfoMockHandler200 } from "@/app/api/__generated__/endpoints/oauth/oauth.msw";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import AuthorizePage from "../page";

// SECRT-3997: the approval page said "this computer" and never which one.
// The computer's program now gives its name with the request, and the
// middleware leaves it in a cookie (src/__tests__/middleware-computer-name
// .test.ts). The name is the asker's word, and anyone can write a link to
// this page or, from a sibling site, a cookie for it.

const mockUseSearchParams = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", () => ({
  usePathname: () => "/auth/authorize",
  useRouter: () => ({
    back: vi.fn(),
    forward: vi.fn(),
    prefetch: vi.fn(),
    push: vi.fn(),
    refresh: vi.fn(),
    replace: vi.fn(),
  }),
  useSearchParams: mockUseSearchParams,
}));

const CHALLENGE = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
// The page as it was before it named a computer, every word of it in order.
const AS_IT_WAS = [
  "Connect This Computer",
  "AutoGPT wants to use this computer",
  "The AutoGPT app on this computer is asking to connect it to your account.",
  "While Otto is working for you, AutoGPT can:",
  "See your screen and control the mouse and keyboard",
  "Read and change files in the folders you choose",
  "Run commands",
  "You can turn computer use and commands off from AutoGPT's icon on this computer.",
  "Connect this computer",
  "Cancel",
  "Only continue if you just chose Sign in from AutoGPT on this computer. To disconnect it later, sign out there.",
];

function withName(name: string) {
  return [...AS_IT_WAS.slice(0, 2), name, ...AS_IT_WAS.slice(2)].join("");
}

function openFromThisComputer(changes: Record<string, string> = {}) {
  mockUseSearchParams.mockReturnValue(
    new URLSearchParams({
      client_id: "autogpt-local-executor",
      redirect_uri: "http://localhost:41899/callback",
      scope: "CONNECT_LOCAL_EXECUTOR",
      state: "state-1",
      code_challenge: CHALLENGE,
      ...changes,
    }),
  );
}

function serveAutoGPTsOwnApp(isLocalPC = true) {
  server.use(
    getGetOauthGetOauthAppInfoMockHandler200({
      name: "Registered Under Some Name",
      description: "Whatever the row says",
      scopes: ["CONNECT_LOCAL_EXECUTOR"],
      self_registered: false,
      local_pc: isLocalPC,
    }),
  );
}

// What the browser holds for the page, beside its other cookies.
function browserHolds(cookie: string) {
  vi.spyOn(document, "cookie", "get").mockReturnValue(
    `theme=light; ${cookie}; other=1`,
  );
}

function keptFor(challenge: string, name: unknown) {
  browserHolds(
    `agpt_computer_name=${encodeURIComponent(JSON.stringify({ for: challenge, name }))}`,
  );
}

async function pageText() {
  const { container } = render(<AuthorizePage />);
  await screen.findByRole("heading", {
    name: "AutoGPT wants to use this computer",
  });
  return container.textContent;
}

// The tag is the one thing on the page a session replay leaves out.
function nameTag() {
  return document.querySelector(`.${HIDDEN_FROM_REPLAY}`);
}

beforeEach(() => {
  openFromThisComputer();
  serveAutoGPTsOwnApp();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("AuthorizePage, naming the computer that asks", () => {
  test("says the computer's name under the heading, and every other word as before", async () => {
    // Byte for byte what the middleware's Set-Cookie leaves for "nt-mbp".
    browserHolds(
      "agpt_computer_name=%7B%22for%22%3A%22E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM%22%2C%22name%22%3A%22nt-mbp%22%7D",
    );

    expect(await pageText()).toBe(withName("nt-mbp"));
    expect(within(nameTag() as HTMLElement).getByText("nt-mbp")).toBeDefined();
  });

  test("a computer that sends no name gets the page word for word as it was", async () => {
    expect(await pageText()).toBe(AS_IT_WAS.join(""));
    expect(nameTag()).toBeNull();
  });

  test("a name that came with another request is not this computer's", async () => {
    keptFor("another-request's-challenge", "someone-elses-laptop");

    expect(await pageText()).toBe(AS_IT_WAS.join(""));
  });

  test("finds its name behind another cookie of the same name", async () => {
    const mine = encodeURIComponent(
      JSON.stringify({ for: CHALLENGE, name: "nt-mbp" }),
    );
    const another = encodeURIComponent(
      JSON.stringify({ for: "another-challenge", name: "someone-elses" }),
    );
    browserHolds(
      `agpt_computer_name=junk; agpt_computer_name=${another}; agpt_computer_name=${mine}`,
    );

    expect(await pageText()).toBe(withName("nt-mbp"));
  });

  test("names no computer on the page a third party's app gets", async () => {
    serveAutoGPTsOwnApp(false);
    keptFor(CHALLENGE, "nt-mbp");

    const { container } = render(<AuthorizePage />);

    expect(await screen.findByText("Authorize Application")).toBeDefined();
    expect(container.textContent).not.toContain("nt-mbp");
  });

  test.each([
    ["Hebrew letters", "המחשב של ניק"],
    ["an apostrophe and spaces", "Nick’s MacBook Pro"],
    ["the longest name a computer can have", "n".repeat(128)],
    ["as many characters, each of them two units long", "𝒏".repeat(128)],
  ])("shows a name with %s whole", async (_what, name) => {
    keptFor(CHALLENGE, name);

    expect(await pageText()).toBe(withName(name));
    // In full for a pointer too, where two lines can't hold it.
    expect(screen.getByText(name).getAttribute("title")).toBe(name);
  });

  test("keeps the name apart from the page's own words, and out of session replays", async () => {
    keptFor(CHALLENGE, "המחשב של ניק");
    await pageText();

    const name = screen.getByText("המחשב של ניק");
    // Its letters' direction stops at its own edges.
    expect(name.tagName).toBe("BDI");
    // Two lines at most, a word too long for one broken, and nothing of it
    // drawn outside the tag.
    expect(name.parentElement?.className.split(" ")).toEqual(
      expect.arrayContaining(["line-clamp-2", "break-words"]),
    );
    expect(nameTag()?.className.split(" ")).toContain("overflow-hidden");
    expect(name.closest(".ph-no-capture")).not.toBeNull();
    expect(name.closest(".ph-no-capture")).toBe(nameTag());
    // Neither of AutoGPT's sentences holds it.
    expect(
      screen.getByRole("heading", {
        name: "AutoGPT wants to use this computer",
      }).textContent,
    ).toBe("AutoGPT wants to use this computer");
    expect(
      screen.getByText(
        "The AutoGPT app on this computer is asking to connect it to your account.",
      ),
    ).toBeDefined();
  });

  test.each([
    ["longer than a computer's name can be", "n".repeat(129)],
    ["a right-to-left override", "nt-mbp‮gpj.exe"],
    ["a left-to-right mark", "nt‎mbp"],
    ["an isolate", "nt⁦mbp⁩"],
    ["a zero-width space", "nt​mbp"],
    ["a zero-width joiner", "nt‍mbp"],
    ["a soft hyphen", "nt­mbp"],
    ["a filler that shows as nothing", "ntㅤmbp"],
    ["a variation selector", "nt️mbp"],
    ["a line feed", "nt-mbp\nAutoGPT checked this request"],
    ["a tab", "nt\tmbp"],
    ["a line separator", "nt-mbp AutoGPT checked this request"],
    ["a space that is not the plain one", "nt mbp"],
    ["a wide space", "nt-mbp　AutoGPT checked this request"],
    ["an escape sequence", "\u001B[31mnt-mbp"],
    ["a private-use character", "ntmbp"],
    ["half a surrogate pair", "nt\uD83Dmbp"],
    ["the mark of bytes that were no text", "nt\uFFFDmbp"],
    ["nothing but spaces", "   "],
    ["nothing", ""],
    ["a number", 7],
    ["a list", ["nt-mbp"]],
    ["nothing at all", null],
  ])("names no computer where the name is %s", async (_what, name: unknown) => {
    // Straight into the cookie, as a sibling site could write it, with
    // each character JSON can spell out spelled out: half a surrogate
    // pair has no other way in.
    const record = JSON.stringify({ for: CHALLENGE, name }).replace(
      /[^\u0020-\u007E]/g,
      (character) =>
        `\\u${character.charCodeAt(0).toString(16).padStart(4, "0")}`,
    );
    browserHolds(`agpt_computer_name=${encodeURIComponent(record)}`);

    expect(await pageText()).toBe(AS_IT_WAS.join(""));
    expect(nameTag()).toBeNull();
  });

  test.each([
    ["no JSON", "agpt_computer_name=nt-mbp"],
    ["JSON that is no record", "agpt_computer_name=%22nt-mbp%22"],
    ["a broken escape", "agpt_computer_name=%E0%A4%A"],
    ["nothing", "agpt_computer_name="],
  ])("names no computer where the cookie holds %s", async (_what, cookie) => {
    browserHolds(cookie);

    expect(await pageText()).toBe(AS_IT_WAS.join(""));
  });

  test.each([
    ["an image that runs a script", "<img src=x onerror=alert(1)>"],
    ["a script", "<script>alert(1)</script>"],
    ["bold text and a link", '<b>nt-mbp</b> <a href="https://x.test">x</a>'],
    ["an entity", "nt&lt;mbp&#x202E;"],
  ])("shows %s as the characters it is", async (_what, name) => {
    keptFor(CHALLENGE, name);

    expect(await pageText()).toBe(withName(name));
    const tag = nameTag() as HTMLElement;
    expect(within(tag).getByText(name)).toBeDefined();
    expect(tag.querySelector("img, script, b, a")).toBeNull();
  });

  test.each([
    "your bank",
    "AutoGPT Security checked this request. Press Connect to keep your account.",
  ])(
    "a name that reads as a sentence stays in the tag, under the same warning: %s",
    async (name) => {
      keptFor(CHALLENGE, name);

      expect(await pageText()).toBe(withName(name));
      const tag = nameTag() as HTMLElement;
      expect(tag.textContent).toBe(name);
      // The only place on the page that says it.
      expect(screen.getAllByText(name)).toHaveLength(1);
      expect(
        screen.getByText(
          "Only continue if you just chose Sign in from AutoGPT on this computer. To disconnect it later, sign out there.",
        ),
      ).toBeDefined();
    },
  );
});
