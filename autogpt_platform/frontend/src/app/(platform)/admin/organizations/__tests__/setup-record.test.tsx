import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  accounts,
  answers,
  EMAIL,
  findDialog,
  findRow,
  openRecord,
  press,
  SETUP,
  SETUPS,
  waiting,
  expectPrivate,
} from "./setups";

const mockToast = vi.hoisted(() => vi.fn());
const mockPush = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: expectPrivate(mockToast) }),
}));
vi.mock("next/navigation", () => ({
  usePathname: () => "/admin/organizations",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
  useRouter: () => ({ push: mockPush }),
}));
const staff = vi.hoisted(() => ({ name: "Dana Whitlock" }));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { user_metadata: { name: staff.name } } }),
}));

const writeText = vi.fn();

beforeEach(() => {
  mockToast.mockReset();
  mockPush.mockReset();
  writeText.mockReset().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
  vi.useFakeTimers({
    now: new Date("2026-12-23T15:00:00Z"),
    toFake: ["Date"],
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("A setup's record", () => {
  it.each([
    [
      "no_account",
      "Hasn't signed up, saved today",
      "Nothing is given until they sign up with this address and verify it.",
      null,
    ],
    [
      "email_not_verified",
      "Signed up, not verified, saved today",
      "They signed up. Nothing is given until they verify this address.",
      null,
    ],
    [
      "next_sign_in",
      "At their next sign-in, saved today",
      "It is given the next time they sign in.",
      null,
    ],
    [
      "organization",
      "No organization yet, saved today",
      "Organizations are on for them. The one they create starts with this plan.",
      null,
    ],
    [
      "tier_unknown",
      "Waiting on a server update",
      "A newer version saved this tier. It is given once every server has that version.",
      null,
    ],
    [
      "name_taken",
      "Name taken",
      "They already have an organization called Acme, so this one needs another name.",
      "Rename",
    ],
    [
      "choice_needed",
      "Which organization?",
      "They made several organizations that have no plan. Which one is this for?",
      "Choose",
    ],
    [
      "ended",
      "Last day passed",
      "The plan's last day passed before they signed up, so nothing was given.",
      "Change last day",
    ],
    [
      "access_revoked",
      "Access taken back",
      "Organizations were turned off for them, so nothing is given.",
      "Give it again",
    ],
    [
      "organization_unavailable",
      "Organization not available",
      "Acme has a plan now, or isn't theirs any more.",
      "Choose another",
    ],
    [
      "account_unavailable",
      "Account closed",
      "Their account is closed or banned, so nothing is given while it is.",
      "Open account",
    ],
    [
      "one_from_a_newer_server",
      "Waiting",
      "This page doesn't know what the setup waits for. Load the page again.",
      null,
    ],
  ])("says what %s means and names its fix", async (state, word, why, fix) => {
    waiting(() => [{ ...SETUP, state }]);
    render(<TeamCustomers />);
    const record = await openRecord("Acme");

    expect(record.getByText(word)).toBeDefined();
    expect(record.getByText(why)).toBeDefined();
    if (fix) {
      expect(record.getByRole("button", { name: fix })).toBeDefined();
      expect(record.queryByRole("button", { name: "Change" })).toBeNull();
    } else {
      expect(record.getByRole("button", { name: "Change" })).toBeDefined();
    }
    const canCopy =
      fix === null &&
      !["tier_unknown", "one_from_a_newer_server"].includes(state);
    expect(
      record.queryAllByRole("button", { name: "Copy message" }),
    ).toHaveLength(canCopy ? 1 : 0);
  });

  it("shows its terms, and leaves out what it hasn't", async () => {
    waiting(() => [
      { ...SETUP, about: "They bake bread." },
      {
        ...SETUP,
        id: "setup-2",
        email: "omar@greylag.test",
        organization_name: null,
        ends_at: null,
        credits: null,
        credit_reference: null,
        note: null,
        seats: 1,
        created_at: "2025-12-24T10:00:00Z",
      },
    ]);
    const { unmount } = render(<TeamCustomers />);
    const whole = await openRecord("Acme");
    const facts = () =>
      whole
        .getAllByRole("term")
        .map((term) => [
          term.textContent,
          term.nextElementSibling?.textContent,
        ]);
    expect(facts()).toEqual([
      ["Plan", "Business, 15 seats"],
      ["Last day", "Jun 30, 2027"],
      ["Credits", "$2,500.00 for INV-1042"],
      ["About", "Written"],
      ["Note", "Annual plan"],
    ]);
    expect(whole.getByText("Saved Dec 23.")).toBeDefined();
    unmount();

    render(<TeamCustomers />);
    const bare = await openRecord("No name yet");
    expect(bare.getByText("Business, 1 seat")).toBeDefined();
    expect(bare.getByText("No last day")).toBeDefined();
    expect(bare.getByText("None")).toBeDefined();
    expect(bare.queryByText("Note")).toBeNull();
    expect(bare.getByText("Saved Dec 24, 2025.")).toBeDefined();
  });

  it.each([
    [
      "signs up, for a named organization",
      {},
      `Hello,

Your AutoGPT Team plan is ready: 15 seats, through Jun 30, 2027, with $2,500.00 of credits.

1. Sign up at ${window.location.host} with exactly this address: ${EMAIL}
2. Verify it from the email we send you.

Acme will be there when you sign in, with all of it.

Dana, AutoGPT`,
    ],
    [
      "signs up and names it, without credits or a last day",
      {
        organization_name: null,
        credits: null,
        credit_reference: null,
        ends_at: null,
        tier: "PRO",
      },
      `Hello,

Your AutoGPT Pro plan is ready: 15 seats, with no last day.

1. Sign up at ${window.location.host} with exactly this address: ${EMAIL}
2. Verify it from the email we send you.
3. Name your organization and create it. It starts with all of it.

Dana, AutoGPT`,
    ],
    [
      "verifies the address",
      { state: "email_not_verified" },
      `Hello,

You're one step away. Open the email AutoGPT sent to ${EMAIL} and verify your address.

Acme starts right after, with the Team plan, 15 seats and $2,500.00 of credits.

Dana, AutoGPT`,
    ],
    [
      "creates the organization",
      {
        state: "organization",
        organization_name: null,
        credits: null,
        credit_reference: null,
      },
      `Hello,

Your AutoGPT Team plan is waiting. Sign in at ${window.location.host} with ${EMAIL} and press "Create organization". It starts with the Team plan and 15 seats.

Dana, AutoGPT`,
    ],
    [
      "signs in, to a new organization, this year",
      { state: "next_sign_in", ends_at: "2026-12-31T00:00:00Z" },
      `Hello,

Your AutoGPT Team plan is ready. Sign in at ${window.location.host} with ${EMAIL}.

Acme is there, with the Team plan, 15 seats and $2,500.00 of credits, through Dec 30. Home asks who is joining you.

Dana, AutoGPT`,
    ],
    [
      "signs in, to one they had",
      { state: "next_sign_in", organization_id: "org-acme" },
      `Hello,

Your AutoGPT Team plan is ready. Sign in at ${window.location.host} with ${EMAIL}.

Acme is there, with the Team plan, 15 seats and $2,500.00 of credits, through Jun 30, 2027.

Dana, AutoGPT`,
    ],
  ])("copies the message for a buyer who %s", async (_, setup, message) => {
    waiting(() => [{ ...SETUP, ...setup }]);
    render(<TeamCustomers />);
    const name = "organization_name" in setup ? "No name yet" : "Acme";
    press(await openRecord(name), "Copy message");

    await waitFor(() => expect(mockToast).toHaveBeenCalled());
    expect(writeText).toHaveBeenCalledWith(message);
    expect(mockToast).toHaveBeenCalledWith({
      title: `Copied the message for ${EMAIL}`,
      variant: "success",
    });
  });

  it("doesn't sign with an email address", async () => {
    staff.name = "dana@agpt.test";
    try {
      waiting(() => [SETUP]);
      render(<TeamCustomers />);
      press(await openRecord("Acme"), "Copy message");
      await waitFor(() => expect(writeText).toHaveBeenCalled());

      expect(writeText.mock.calls[0][0]).toMatch(
        /with all of it\.\n\nAutoGPT$/,
      );
    } finally {
      staff.name = "Dana Whitlock";
    }
  });

  it("says when the message couldn't be copied", async () => {
    writeText.mockRejectedValue(new Error("denied"));
    waiting(() => [SETUP]);
    render(<TeamCustomers />);
    press(await openRecord("Acme"), "Copy message");

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: "Couldn't copy the message",
        variant: "destructive",
      }),
    );
  });

  it("opens a closed account by its id, which keeps the address out of the page's own", async () => {
    waiting(() => [{ ...SETUP, state: "account_unavailable" }]);
    accounts({ email: EMAIL, id: "user-7", banned: true });
    render(<TeamCustomers />);
    const [link] = (await findRow("Acme")).getAllByRole("button", {
      name: "Open account",
    });
    link.click();

    await waitFor(() =>
      expect(mockPush).toHaveBeenCalledWith("/admin/users?user=user-7"),
    );
  });

  it.each([
    [
      {
        status: 409,
        body: {
          detail: "More than one account signs in with this address.",
          code: "several_accounts",
        },
      },
      "More than one account signs in with this address.",
    ],
    [{ status: 500, body: { detail: "Down" } }, "Try again."],
  ])(
    "says why the account can't be opened, and to try again only where that helps",
    async (answer, description) => {
      waiting(() => [{ ...SETUP, state: "account_unavailable" }]);
      server.use(http.post(`${SETUPS}/check-address`, answers(answer).handler));
      render(<TeamCustomers />);
      const [link] = (await findRow("Acme")).getAllByRole("button", {
        name: "Open account",
      });
      link.click();

      await waitFor(() =>
        expect(mockToast).toHaveBeenCalledWith({
          title: "Couldn't open the account",
          description,
          variant: "destructive",
        }),
      );
      expect(mockPush).not.toHaveBeenCalled();
    },
  );

  it("cancels a setup after saying what they lose", async () => {
    let isCanceled = false;
    waiting(() => (isCanceled ? [] : [{ ...SETUP, gave_access: true }]));
    server.use(
      http.delete(`${SETUPS}/setup-1`, () => {
        isCanceled = true;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    render(<TeamCustomers />);
    press(await openRecord("Acme"), "Cancel setup");
    const dialog = await findDialog("Cancel this setup?");
    expect(dialog.getByText(EMAIL)).toBeDefined();
    expect(
      dialog.getByText(
        "They get no plan, seats or credits, and organizations turn off for them, except one that has a plan.",
      ),
    ).toBeDefined();
    expect(dialog.getByText("INV-1042 is free to use again.")).toBeDefined();
    press(dialog, "Cancel setup");

    expect(await screen.findByText(/No team customers yet/)).toBeDefined();
    expect(mockToast).toHaveBeenCalledWith({
      title: `Canceled the setup for ${EMAIL}`,
      variant: "success",
    });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it.each([
    [
      "refused",
      {
        status: 409,
        body: {
          detail:
            "The customer signed in while this was being canceled. Reload to see where it stands.",
        },
      },
      "The customer signed in while this was being canceled. Reload to see where it stands.",
    ],
    [
      "not answered",
      { status: 0 },
      "No answer came, so it isn't known whether the setup was canceled. Close this and look at the list.",
    ],
  ])("doesn't say it is canceled when that is %s", async (_, answer, why) => {
    waiting(() => [SETUP]);
    server.use(http.delete(`${SETUPS}/setup-1`, answers(answer).handler));
    render(<TeamCustomers />);
    press(await openRecord("Acme"), "Cancel setup");
    const dialog = await findDialog("Cancel this setup?");
    press(dialog, "Cancel setup");

    expect(await dialog.findByText(why)).toBeDefined();
    expect(mockToast).not.toHaveBeenCalled();
  });

  it.each([
    ["a computer", 1440],
    ["a phone", 390],
  ])(
    "gives the focus back on %s to the row, or to the page's header once that is gone",
    async (_, width) => {
      vi.stubGlobal("innerWidth", width);
      let isCanceled = false;
      waiting(() => (isCanceled ? [] : [SETUP]));
      server.use(
        http.delete(`${SETUPS}/setup-1`, () => {
          isCanceled = true;
          return new HttpResponse(null, { status: 204 });
        }),
      );
      render(<TeamCustomers />);
      const row = await screen.findByRole("button", { name: "Open Acme" });
      row.focus();
      press(await openRecord("Acme"), "Close");
      await waitFor(() => expect(document.activeElement).toBe(row));

      press(await openRecord("Acme"), "Cancel setup");
      press(await findDialog("Cancel this setup?"), "Cancel setup");
      await waitFor(() =>
        expect(document.activeElement).toBe(screen.getByRole("banner")),
      );
    },
  );

  it("keeps the address out of what clicks and replays record", async () => {
    waiting(() => [SETUP]);
    render(<TeamCustomers />);
    press(await openRecord("Acme"), "Cancel setup");
    await findDialog("Cancel this setup?");

    const shown = within(document.body).getAllByText(EMAIL);
    expect(shown.length).toBeGreaterThan(2);
    for (const element of shown) {
      expect(element.closest(".ph-no-capture")).not.toBeNull();
    }
  });
});
