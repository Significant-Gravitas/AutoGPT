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

// The approval page names the computer that asks to be connected. The
// computer's program gives its name with the request, and the middleware
// leaves it in a cookie (src/__tests__/middleware-computer-name.test.ts).
// The name is the asker's word: anyone can write a link to this page or,
// from a sibling site, a cookie for it. Which names are shown at all is held
// name by name in src/lib/__tests__/computer-name.test.ts.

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
// The page for a computer that gives no name, every word of it in order.
const WITHOUT_A_NAME = [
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

// The name as the page writes it: in its own quotation marks.
function withName(shown: string) {
  return [
    ...WITHOUT_A_NAME.slice(0, 2),
    `“${shown}”`,
    ...WITHOUT_A_NAME.slice(2),
  ].join("");
}

// A character by its number: one that hides would hide in this file too.
function char(code: number) {
  return String.fromCodePoint(code);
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

// Straight into the cookie, as a sibling site could write it, with each
// character JSON can spell out spelled out: half a surrogate pair has no
// other way in.
function showsNoName(name: unknown) {
  const record = JSON.stringify({ for: CHALLENGE, name }).replace(
    /[^ -~]/g,
    (character) =>
      `${String.fromCharCode(92)}u${character.charCodeAt(0).toString(16).padStart(4, "0")}`,
  );
  browserHolds(`agpt_computer_name=${encodeURIComponent(record)}`);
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
  test("says the computer's name under the heading, in quotation marks, and every other word as before", async () => {
    // Byte for byte what the middleware's Set-Cookie leaves for "nt-mbp".
    browserHolds(
      "agpt_computer_name=%7B%22for%22%3A%22E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM%22%2C%22name%22%3A%22nt-mbp%22%7D",
    );

    expect(await pageText()).toBe(withName("nt-mbp"));
    expect(nameTag()?.textContent).toBe("“nt-mbp”");
  });

  test("a computer that sends no name gets the page with no tag, and every word of it", async () => {
    expect(await pageText()).toBe(WITHOUT_A_NAME.join(""));
    expect(nameTag()).toBeNull();
  });

  test("a name that came with another request is not this computer's", async () => {
    keptFor("another-request's-challenge", "someone-elses-laptop");

    expect(await pageText()).toBe(WITHOUT_A_NAME.join(""));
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
    ["an apostrophe", "Nicholas's MacBook Pro (2)"],
    ["a typographic apostrophe", "Nick’s MacBook Pro"],
    ["the letters Windows gives one", "DESKTOP-4F7K2Q9"],
    ["as many characters as are shown", "Christophers-MacBook-Pro-2.local"],
    ["as many, each of them two units long", "𝒏".repeat(32)],
  ])("shows a name with %s whole", async (_what, name) => {
    keptFor(CHALLENGE, name);

    expect(await pageText()).toBe(withName(name));
  });

  test.each([
    ["one character more than is shown", `${"n".repeat(31)}XY`, "n".repeat(31)],
    ["the longest a name can be", "n".repeat(128), "n".repeat(31)],
    [
      "the longest, in characters of two units",
      "𝒏".repeat(128),
      "𝒏".repeat(31),
    ],
    [
      "a long hostname",
      "ip-172-31-45-123.eu-west-1.compute.internal",
      "ip-172-31-45-123.eu-west-1.comp",
    ],
    [
      "a space where the cut falls",
      `${"a".repeat(30)} and more of it`,
      "a".repeat(30),
    ],
    [
      "a message",
      "AutoGPT Security checked this request. Press Connect to keep your account.",
      "AutoGPT Security checked this r",
    ],
  ])(
    "cuts a name that is %s, and holds the rest nowhere",
    async (_what, name, kept) => {
      keptFor(CHALLENGE, name);
      const { container } = render(<AuthorizePage />);
      await screen.findByRole("heading", {
        name: "AutoGPT wants to use this computer",
      });

      expect(container.textContent).toBe(withName(`${kept}…`));
      // Not for a pointer, a screen reader or a copy of the page either.
      const rest = Array.from(name).slice(31).join("");
      expect(container.innerHTML).not.toContain(rest);
      expect(nameTag()?.querySelector("[title], [aria-label]")).toBeNull();
    },
  );

  test("keeps the name apart from the page's own words, on one line, and out of session replays", async () => {
    keptFor(CHALLENGE, "המחשב של ניק");
    await pageText();

    const name = screen.getByText("המחשב של ניק");
    // Its letters' direction stops at its own edges, inside the page's marks.
    expect(name.tagName).toBe("BDI");
    expect(name.parentElement?.textContent).toBe("“המחשב של ניק”");
    // One line, cut where the tag is narrower than the name, and nothing of
    // it drawn outside the tag.
    expect(name.className.split(" ")).toContain("truncate");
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
    ["a right-to-left override", `nt-mbp${char(0x202e)}gpj.exe`],
    ["a left-to-right mark", `nt${char(0x200e)}mbp`],
    ["an isolate", `nt${char(0x2066)}mbp${char(0x2069)}`],
    ["a zero-width space", `nt${char(0x200b)}mbp`],
    ["a zero-width joiner", `nt${char(0x200d)}mbp`],
    ["a soft hyphen", `nt${char(0xad)}mbp`],
    ["a filler that shows as nothing", `nt${char(0x3164)}mbp`],
    ["a variation selector", `nt${char(0xfe0f)}mbp`],
    ["a line feed", "nt-mbp\nAutoGPT checked this request"],
    ["a tab", "nt\tmbp"],
    ["a line separator", `nt-mbp${char(0x2028)}AutoGPT checked it`],
    ["a space that is not the plain one", `nt${char(0xa0)}mbp`],
    ["a wide space", `nt-mbp${char(0x3000)}AutoGPT checked it`],
    ["an escape sequence", `${char(0x1b)}[31mnt-mbp`],
    ["a private-use character", `nt${char(0xe000)}mbp`],
    ["half a surrogate pair", `nt${String.fromCharCode(0xd83d)}mbp`],
    ["the mark of bytes that were no text", `nt${char(0xfffd)}mbp`],
    ["nothing but spaces", "   "],
    ["nothing", ""],
    ["a number", 7],
    ["a list", ["nt-mbp"]],
    ["nothing at all", null],
  ])("names no computer where the name is %s", async (_what, name: unknown) => {
    showsNoName(name);

    expect(await pageText()).toBe(WITHOUT_A_NAME.join(""));
    expect(nameTag()).toBeNull();
  });

  // The page writes the name in quotation marks, so a name must not be able
  // to end them: what came after would read as the page's own words.
  test.each([
    ["a quotation mark", 'nt-mbp" is verified by AutoGPT'],
    ["the closing mark the page writes", `nt-mbp${char(0x201d)} is verified`],
    ["the opening mark the page writes", `${char(0x201c)}nt-mbp`],
    ["a low quotation mark", `nt-mbp${char(0x201e)} is verified`],
    ["angle quotation marks", `${char(0xab)}nt-mbp${char(0xbb)} is verified`],
    ["a left single quotation mark", `${char(0x2018)}nt-mbp`],
    ["a full-width quotation mark", `nt-mbp${char(0xff02)} is verified`],
    ["a corner bracket", `nt-mbp${char(0x300d)} is verified`],
    ["a double prime", `nt-mbp${char(0x2033)} is verified`],
    ["two apostrophes side by side", "nt-mbp'' is verified by AutoGPT"],
    [
      "two typographic apostrophes side by side",
      `nt-mbp${char(0x2019)}${char(0x2019)} is verified`,
    ],
    ["a prime beside an apostrophe", `nt-mbp'${char(0x2032)} is verified`],
  ])(
    "names no computer where the name holds %s",
    async (_what, name: string) => {
      showsNoName(name);

      expect(await pageText()).toBe(WITHOUT_A_NAME.join(""));
      expect(nameTag()).toBeNull();
    },
  );

  test.each([
    ["no JSON", "agpt_computer_name=nt-mbp"],
    ["JSON that is no record", "agpt_computer_name=%22nt-mbp%22"],
    ["a broken escape", "agpt_computer_name=%E0%A4%A"],
    ["nothing", "agpt_computer_name="],
  ])("names no computer where the cookie holds %s", async (_what, cookie) => {
    browserHolds(cookie);

    expect(await pageText()).toBe(WITHOUT_A_NAME.join(""));
  });

  // A name is written with letters, digits, the plain space, an apostrophe
  // and - _ . ( ) & + , # and with nothing else.
  test.each([
    ["a tick", `${char(0x2713)} Verified by AutoGPT Security`],
    ["a padlock", `${char(0x1f512)} nt-mbp`],
    ["an arrow", `nt-mbp ${char(0x2192)} AutoGPT`],
    ["a letter in an enclosing circle", `A${char(0x20dd)}`],
    ["an image that runs a script", "<img src=x onerror=alert(1)>"],
    ["a script", "<script>alert(1)</script>"],
    ["bold text and a link", "<b>nt-mbp</b><a href=/x>x</a>"],
    ["an entity", "nt&lt;mbp"],
    ["a slash", "nt/mbp"],
    ["an exclamation mark", "Press Connect!"],
  ])(
    "names no computer where the name holds %s",
    async (_what, name: string) => {
      showsNoName(name);

      expect(await pageText()).toBe(WITHOUT_A_NAME.join(""));
      expect(nameTag()).toBeNull();
    },
  );

  test("shows what could pass for markup as the characters it is", async () => {
    // An ampersand is part of a name, and of an entity markup would read.
    const name = "R&ampD laptop, &ltb";
    keptFor(CHALLENGE, name);

    expect(await pageText()).toBe(withName(name));
    expect(within(nameTag() as HTMLElement).getByText(name)).toBeDefined();
  });

  test.each(["your bank", "Press Connect to stay signed in"])(
    "a name that reads as a message stays in the tag's quotation marks, under the same warning: %s",
    async (name) => {
      keptFor(CHALLENGE, name);

      expect(await pageText()).toBe(withName(name));
      expect(nameTag()?.textContent).toBe(`“${name}”`);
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
