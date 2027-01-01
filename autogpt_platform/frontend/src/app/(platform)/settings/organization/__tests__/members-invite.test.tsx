import {
  getDeleteV2RevokeInvitationMockHandler,
  getGetV2ListPendingInvitationsMockHandler,
  getPostV2CreateInvitationMockHandler,
  getPostV2ResendInvitationMockHandler,
} from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import {
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2ListWorkspacesMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { InvitationCreateResponse } from "@/app/api/__generated__/models/invitationCreateResponse";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  OWNER_MEMBER,
  ADMIN_MEMBER,
  BILLING_MEMBER,
  DEFAULT_TEAM,
  ENGINEERING_TEAM,
  MARKETING_TEAM,
  PLAIN_MEMBER,
  TEAM_ORG,
  TEAM_PLAN,
  invitedTo,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
} from "./fixtures";

const toastSpy = vi.hoisted(() => vi.fn());

const address = vi.hoisted(() => ({ params: "tab=members" }));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useSearchParams: () => new URLSearchParams(address.params),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/settings/organization",
  useParams: () => ({}),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return {
    ...actual,
    toast: (...args: Parameters<typeof actual.toast>) => toastSpy(...args),
  };
});

// Wednesday.
const NOW = new Date("2026-12-23T15:00:00Z");
const IN_A_WEEK = new Date("2026-12-30T15:00:00Z");
const AS_MEMBER = { is_admin: false, is_billing_manager: false, team_ids: [] };

function invitation(
  email: string,
  created: string,
  expires: string,
  changes: Partial<InvitationResponse> = {},
): InvitationResponse {
  return {
    id: `inv-${email}`,
    email,
    ...AS_MEMBER,
    created_at: new Date(created),
    expires_at: new Date(expires),
    ...changes,
  };
}

const MEI = invitation(
  "mei@acme.test",
  "2026-12-21T16:00:00Z",
  "2026-12-28T16:00:00Z",
  invitedTo(MARKETING_TEAM),
);
const LAPSED = invitation(
  "books@acme.test",
  "2026-12-14T16:00:00Z",
  "2026-12-21T16:00:00Z",
);
const LAPSED_BILLING = { ...LAPSED, is_billing_manager: true };

const linkFor = (email: string) =>
  `https://app.example.test/org/invite/${email}`;

function made(
  email: string,
  changes: Partial<InvitationCreateResponse> = {},
): InvitationCreateResponse {
  return {
    ...invitation(email, NOW.toISOString(), IN_A_WEEK.toISOString()),
    token: `token-${email}`,
    email_sent: true,
    join_url: linkFor(email),
    ...changes,
  };
}

interface Sent {
  email: string;
  [key: string]: unknown;
}

// Every request that changes an invitation, in the order it arrived.
function serveInvitations(
  answer: (email: string) => InvitationCreateResponse | Response = made,
) {
  const requests: (Sent | string)[] = [];
  server.use(
    http.post("*/api/orgs/:orgId/invitations", async ({ request }) => {
      const body = (await request.json()) as Sent;
      requests.push(body);
      const reply = answer(body.email);
      return reply instanceof Response ? reply : HttpResponse.json(reply);
    }),
    http.delete("*/api/orgs/:orgId/invitations/:id", ({ params }) => {
      requests.push(`take back ${String(params.id)}`);
      return new HttpResponse(null, { status: 204 });
    }),
  );
  return requests;
}

const refuse = (status: number, detail: string) =>
  HttpResponse.json({ detail }, { status });

async function openInvite(options?: Parameters<typeof render>[1]) {
  render(<OrganizationSettingsPage />, options);
  const section = within(await screen.findByTestId("org-members-section"));
  await waitFor(() => expect(section.queryByRole("status")).toBeNull());
  const button = section.getAllByRole<HTMLButtonElement>("button", {
    name: "Invite",
  })[0];
  await waitFor(() => expect(button.disabled).toBe(false));
  await section.findAllByText(/seats?\b/).catch(() => null);
  await userEvent.click(button);
  return within(await screen.findByRole("dialog"));
}

type Panel = Awaited<ReturnType<typeof openInvite>>;

const field = (dialog: Panel) =>
  dialog.getByRole<HTMLInputElement>("textbox", { name: "Email addresses" });

const answers = (dialog: Panel) =>
  within(dialog.getByRole("list", { name: "Email addresses" }))
    .getAllByRole("listitem")
    .map((row) => row.textContent?.replaceAll("\u00a0", " "));

const results = (dialog: Panel) =>
  dialog
    .getAllByRole("listitem")
    .map((row) => row.textContent?.replaceAll("\u00a0", " "));

async function openInvitation(email: string) {
  render(<OrganizationSettingsPage />);
  await userEvent.click(
    await screen.findByRole("button", { name: new RegExp(`^${email}`) }),
  );
  return within(await screen.findByRole("dialog"));
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  toastSpy.mockClear();
  window.localStorage.clear();
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  seedActiveOrg(TEAM_ORG);
});

afterEach(() => {
  vi.useRealTimers();
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("Typing addresses", () => {
  it("answers each address as soon as it ends, giving out seats in order", async () => {
    mockOrg({
      orgInvitations: [MEI, LAPSED],
      plan: { ...TEAM_PLAN, seats: 5, seats_in_use: 3 },
    });
    const dialog = await openInvite();
    expect(
      dialog.getByText(
        "2 of 5 seats are free. An invitation takes one as soon as it's sent.",
      ),
    ).toBeDefined();
    expect(
      dialog.getByRole<HTMLButtonElement>("button", { name: "Send invitation" })
        .disabled,
    ).toBe(true);

    await userEvent.type(
      field(dialog),
      "hana@acme.test,books@acme.test ravi@acme.test bob@acme.test MEI@acme.test ravi.patel@acme ",
    );
    expect(answers(dialog)).toEqual([
      "hana@acme.testTakes a seat",
      "books@acme.testInvited before. Sends a new one",
      "ravi@acme.testNo seat left",
      "bob@acme.testAlready a member",
      "MEI@acme.testInvited, 5 days left",
      "ravi.patel@acmeNot a valid address",
    ]);
    const more = dialog.getByRole("link", { name: "Ask for 1 more seat" });
    expect(more.getAttribute("href")).toBe(
      "/settings/billing?email=seats&count=1",
    );
    expect(more.parentElement?.textContent).toBe(
      "Only 2 seats are free, so 2 of your 3 new people go now. Ask for 1 more seat",
    );
    expect(
      dialog.getByRole("button", { name: "Send 2 invitations" }),
    ).toBeDefined();
  });

  it("keeps what is typed, takes a paste whole, and drops one on request", async () => {
    mockOrg();
    const dialog = await openInvite();
    await expectTypingKept(field(dialog), "hana@acme.test");
    await userEvent.type(field(dialog), "{Enter}");
    expect(field(dialog).value).toBe("");

    await userEvent.click(field(dialog));
    await userEvent.paste("ravi@acme.test\nlin@acme.test; hana@acme.test");
    expect(answers(dialog)).toEqual([
      "hana@acme.testTakes a seat",
      "ravi@acme.testTakes a seat",
      "lin@acme.testTakes a seat",
    ]);
    expect(
      dialog.getByText(
        "Holds 3 of your 13 free seats until they join, or for 7 days.",
      ),
    ).toBeDefined();

    await userEvent.click(
      dialog.getByRole("button", { name: "Take ravi@acme.test off the list" }),
    );
    expect(answers(dialog)).toHaveLength(2);
  });

  it("says so when one takes the last seat, or nobody is new", async () => {
    mockOrg({ plan: { ...TEAM_PLAN, seats: 3, seats_in_use: 2 } });
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "bob@acme.test ");
    expect(
      dialog.getByText("Everyone here is already a member or invited."),
    ).toBeDefined();

    await userEvent.type(field(dialog), "hana@acme.test ");
    expect(answers(dialog)[1]).toBe("hana@acme.testTakes the last seat");
    expect(
      dialog.getByText(
        "Holds your last free seat until they join, or for 7 days.",
      ),
    ).toBeDefined();
  });

  it("speaks of no seats where payments are off", async () => {
    mockOrg({
      plan: {
        ...TEAM_PLAN,
        state: "not_required",
        seats: null,
        seats_in_use: null,
      },
    });
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ");
    expect(answers(dialog)).toEqual(["hana@acme.test"]);
    expect(dialog.queryByText(/seat/)).toBeNull();
    expect(
      dialog.getByRole<HTMLButtonElement>("button", { name: "Send invitation" })
        .disabled,
    ).toBe(false);
  });
});

describe("Who is invited already", () => {
  it("has to be known before anybody is invited", async () => {
    let isDown = true;
    mockOrg();
    server.use(
      http.get("*/api/orgs/:orgId/invitations", () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json([MEI]),
      ),
    );
    render(<OrganizationSettingsPage />);
    expect(await screen.findByText("Couldn't load invitations.")).toBeDefined();
    const invite = screen.getByRole<HTMLButtonElement>("button", {
      name: "Invite",
    });
    expect(invite.disabled).toBe(true);

    isDown = false;
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(invite.disabled).toBe(false));
  });
});

describe("Role and teams", () => {
  it("sends the owner's role and teams with every address, one request each", async () => {
    mockOrg();
    server.use(
      getGetV2ListWorkspacesMockHandler([
        DEFAULT_TEAM,
        MARKETING_TEAM,
        { ...ENGINEERING_TEAM, join_policy: "PRIVATE" },
      ]),
    );
    const requests = serveInvitations();
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ravi@acme.test ");

    await userEvent.click(dialog.getByRole("combobox", { name: "Role" }));
    await userEvent.click(
      await screen.findByRole("option", { name: /^Admin(?! &)/ }),
    );
    expect(dialog.getByText(/They join as admins\.$/)).toBeDefined();
    expect(
      dialog.getByText(
        "They'll need to confirm their email address to accept. If they can't confirm it, invite them as a member and give them the role once they've joined.",
      ),
    ).toBeDefined();

    expect(dialog.queryByRole("button", { name: "General" })).toBeNull();
    const team = dialog.getByRole("button", { name: "Private Engineering" });
    await userEvent.click(team);
    expect(team.getAttribute("aria-pressed")).toBe("true");

    await userEvent.click(
      dialog.getByRole("button", { name: "Send 2 invitations" }),
    );
    await screen.findByRole("dialog", { name: "2 invitations sent" });
    const chosen = {
      is_admin: true,
      is_billing_manager: false,
      team_ids: [ENGINEERING_TEAM.id],
    };
    expect(requests).toEqual([
      { email: "hana@acme.test", ...chosen },
      { email: "ravi@acme.test", ...chosen },
    ]);
  });

  it("names an owner without a name by their role alone", async () => {
    const [owner, ...others] = membersViewedAs(ADMIN_MEMBER);
    mockOrg({ members: [{ ...owner, name: null }, ...others] });
    const dialog = await openInvite();

    expect(
      dialog.getByText(
        "They join as members. Only the owner can invite someone with a role.",
      ),
    ).toBeDefined();
  });

  it("lets an admin invite members only, and not one the owner gave a role", async () => {
    mockOrg({
      members: membersViewedAs(ADMIN_MEMBER),
      orgInvitations: [LAPSED_BILLING],
    });
    const requests = serveInvitations();
    const dialog = await openInvite();

    expect(dialog.queryByRole("combobox")).toBeNull();
    expect(
      dialog.getByText(
        "They join as members. Only Olivia, the owner, can invite someone with a role.",
      ),
    ).toBeDefined();
    expect(dialog.queryByText("Add to teams")).toBeNull();
    await userEvent.type(field(dialog), "books@acme.test hana@acme.test ");
    expect(answers(dialog)[0]).toBe(
      "books@acme.testOnly Olivia can invite them again",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await screen.findByRole("dialog", { name: "1 sent, 1 not sent" });
    expect(requests).toEqual([{ email: "hana@acme.test", ...AS_MEMBER }]);
  });

  it("chooses among many teams on a page of their own", async () => {
    mockOrg();
    server.use(
      getGetV2ListWorkspacesMockHandler([
        DEFAULT_TEAM,
        ...Array.from({ length: 9 }, (_, index) => ({
          ...MARKETING_TEAM,
          id: `team-${index}`,
          name: `Team ${index}`,
        })),
      ]),
    );
    const requests = serveInvitations();
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: /^Choose teams/ }),
    );

    await screen.findByRole("dialog", { name: "Choose teams" });
    await userEvent.click(dialog.getByRole("checkbox", { name: /^Team 3/ }));
    await userEvent.click(dialog.getByRole("button", { name: "Done" }));
    expect(
      dialog.getByRole("button", { name: /^Choose teams\s*Team 3$/ }),
    ).toBeDefined();
    expect(answers(dialog)).toHaveLength(1);

    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await waitFor(() =>
      expect(requests).toEqual([
        { email: "hana@acme.test", ...AS_MEMBER, team_ids: ["team-3"] },
      ]),
    );
  });
});

describe("Sending", () => {
  it("sends an address still in the field, and nothing twice", async () => {
    mockOrg();
    const requests = serveInvitations();
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test Hana@acme.test");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await screen.findByRole("dialog", { name: "Invitation sent" });
    expect(requests).toEqual([{ email: "hana@acme.test", ...AS_MEMBER }]);
  });

  it("takes an expired invitation back before it sends a new one", async () => {
    mockOrg({ orgInvitations: [LAPSED] });
    const requests = serveInvitations();
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "books@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await screen.findByRole("dialog", { name: "Invitation sent" });
    expect(requests).toEqual([
      "take back inv-books@acme.test",
      { email: "books@acme.test", ...AS_MEMBER },
    ]);
  });

  it("lets the owner replace an open invitation that gives a role", async () => {
    mockOrg({ orgInvitations: [{ ...MEI, is_admin: true }] });
    const requests = serveInvitations();
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "mei@acme.test ");
    expect(answers(dialog)).toEqual([
      "mei@acme.testInvited as an admin. This replaces it",
    ]);
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await screen.findByRole("dialog", { name: "Invitation sent" });
    expect(requests).toEqual([{ email: "mei@acme.test", ...AS_MEMBER }]);
  });

  it("can't be closed while it sends, and counts along", async () => {
    let release = () => {};
    const held = new Promise<void>((resolve) => (release = resolve));
    mockOrg();
    server.use(
      getPostV2CreateInvitationMockHandler(async () => {
        await held;
        return made("hana@acme.test");
      }),
    );
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ravi@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send 2 invitations" }),
    );

    try {
      expect(await dialog.findByText("Sending 1 of 2")).toBeDefined();
      expect(dialog.queryByRole("button", { name: "Close" })).toBeNull();
      await userEvent.keyboard("{Escape}");
      expect(dialog.getByText("Sending 1 of 2")).toBeDefined();
    } finally {
      release();
    }
    await screen.findByRole("dialog", { name: "2 invitations sent" });
  });

  it("says what became of each, and tries one again on its own", async () => {
    let isDown = true;
    mockOrg({ plan: { ...TEAM_PLAN, seats: 5, seats_in_use: 2 } });
    let seatsInUse = 2;
    server.use(
      getGetV2GetOrganizationPlanMockHandler(() => ({
        ...TEAM_PLAN,
        seats: 5,
        seats_in_use: seatsInUse,
      })),
    );
    const requests = serveInvitations((email) => {
      if (email === "lin@acme.test" && isDown)
        return refuse(409, "Invitation target changed; retry");
      seatsInUse += 1;
      return made(email, { email_sent: email !== "ravi@acme.test" });
    });
    const dialog = await openInvite();
    await userEvent.type(
      field(dialog),
      "hana@acme.test ravi@acme.test lin@acme.test omar@acme.test zoe@acme.test bob@acme.test ",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Send 3 invitations" }),
    );
    await screen.findByRole("dialog", { name: "2 sent, 3 not sent" });
    await dialog.findByText("Not sent. A seat is free again.");
    expect(results(dialog)).toEqual([
      "hana@acme.testEmailed. They have until Tue, Dec 29.Copy link",
      "ravi@acme.testNot emailed. Send them the link yourself.Copy link",
      "lin@acme.testNot sent. Invitation target changed; retryTry again",
      "omar@acme.testNot sent. A seat is free again.Try again",
      "zoe@acme.testNot sent. No seat is free.Ask for more seats",
      "bob@acme.testNot needed. Bob is already a member.",
    ]);
    expect(
      dialog
        .getByRole("link", { name: "Ask for more seats" })
        .getAttribute("href"),
    ).toBe("/settings/billing?email=seats&count=1");
    expect(
      dialog.getByText(
        "A link is shown only here. Later, sending an invitation again makes a new link and the old one stops working.",
      ),
    ).toBeDefined();

    isDown = false;
    await userEvent.click(
      dialog.getAllByRole("button", { name: "Try again" })[0],
    );
    await screen.findByRole("dialog", { name: "3 sent, 2 not sent" });
    expect(
      requests.filter(
        (r) => typeof r !== "string" && r.email === "hana@acme.test",
      ),
    ).toHaveLength(1);
  });

  it("shows the results while the page is still read again", async () => {
    let arrive = () => {};
    const held = new Promise<void>((resolve) => (arrive = resolve));
    let isHeld = false;
    mockOrg({ plan: { ...TEAM_PLAN, seats: 3, seats_in_use: 2 } });
    server.use(
      getGetV2ListWorkspacesMockHandler(async () => {
        if (isHeld) await held;
        return [];
      }),
    );
    serveInvitations(() => refuse(409, "Try later."));
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ravi@acme.test ");
    isHeld = true;
    try {
      await userEvent.click(
        dialog.getByRole("button", { name: "Send 1 invitation" }),
      );
      await screen.findByRole("dialog", { name: "None were sent" });
      expect(results(dialog)[1]).toBe(
        "ravi@acme.testNot sent. No seat is free.Ask for more seats",
      );
    } finally {
      arrive();
    }
    await waitFor(() =>
      expect(results(dialog)[1]).toBe(
        "ravi@acme.testNot sent. A seat is free again.Try again",
      ),
    );
  });

  it("offers a free seat once when more are invited meanwhile", async () => {
    let arrive = () => {};
    const held = new Promise<void>((resolve) => (arrive = resolve));
    let isHeld = false;
    mockOrg({ plan: { ...TEAM_PLAN, seats: 3, seats_in_use: 2 } });
    server.use(
      getGetV2ListWorkspacesMockHandler(async () => {
        if (isHeld) await held;
        return [];
      }),
    );
    serveInvitations(() => refuse(409, "Try later."));
    const dialog = await openInvite();
    isHeld = true;
    try {
      await userEvent.type(field(dialog), "hana@acme.test ravi@acme.test ");
      await userEvent.click(
        dialog.getByRole("button", { name: "Send 1 invitation" }),
      );
      await screen.findByRole("dialog", { name: "None were sent" });
      await userEvent.click(
        dialog.getByRole("button", { name: "Invite more people" }),
      );
      await userEvent.type(
        field(dialog),
        "lin@acme.test omar@acme.test zoe@acme.test ",
      );
      await userEvent.click(
        dialog.getByRole("button", { name: "Send 1 invitation" }),
      );
      await screen.findByRole("dialog", { name: "None were sent" });
    } finally {
      arrive();
    }
    await dialog.findByText("Not sent. A seat is free again.");
    expect(results(dialog)).toEqual([
      "lin@acme.testNot sent. Try later.Try again",
      "omar@acme.testNot sent. A seat is free again.Try again",
      "zoe@acme.testNot sent. No seat is free.Ask for more seats",
    ]);
  });

  it("keeps the links when the page can't be read again", async () => {
    let hasSent = false;
    const readAgain = vi.fn();
    mockOrg({ members: [OWNER_MEMBER] });
    server.use(
      http.get("*/api/orgs/:orgId/members", () => {
        if (!hasSent) return HttpResponse.json([OWNER_MEMBER]);
        readAgain();
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    serveInvitations((email) => {
      hasSent = true;
      return made(email);
    });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const dialog = await openInvite({ queryClient });
    await userEvent.type(field(dialog), "hana@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await screen.findByRole("dialog", { name: "Invitation sent" });
    await waitFor(() => expect(readAgain).toHaveBeenCalled());
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    const sentTo = within(
      screen.getByRole("dialog", { name: "Invitation sent" }),
    );
    expect(sentTo.getByRole("button", { name: /^Copy link/ })).toBeDefined();
  });

  it("offers no seat when the plan can't be read again", async () => {
    mockOrg({ plan: { ...TEAM_PLAN, seats: 3, seats_in_use: 2 } });
    let hasSent = false;
    const readAgain = vi.fn();
    server.use(
      getGetV2GetOrganizationPlanMockHandler(() => {
        if (hasSent) {
          readAgain();
          throw HttpResponse.json({ detail: "Down" }, { status: 500 });
        }
        return { ...TEAM_PLAN, seats: 3, seats_in_use: 2 };
      }),
    );
    serveInvitations(() => {
      hasSent = true;
      return refuse(409, "Try later.");
    });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const dialog = await openInvite({ queryClient });
    await userEvent.type(field(dialog), "hana@acme.test ravi@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send 1 invitation" }),
    );
    await screen.findByRole("dialog", { name: "None were sent" });
    await waitFor(() => expect(readAgain).toHaveBeenCalled());
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    expect(results(dialog)[1]).toBe(
      "ravi@acme.testNot sent. No seat is free.Ask for more seats",
    );
  });

  it("asks for as many seats as were missing", async () => {
    mockOrg({ plan: { ...TEAM_PLAN, seats: 3, seats_in_use: 2 } });
    serveInvitations();
    const dialog = await openInvite();
    await userEvent.type(
      field(dialog),
      "hana@acme.test ravi@acme.test lin@acme.test ",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Send 1 invitation" }),
    );
    await screen.findByRole("dialog", { name: "1 sent, 2 not sent" });
    expect(
      dialog
        .getAllByRole("link", { name: "Ask for more seats" })
        .map((link) => link.getAttribute("href")),
    ).toEqual(Array(2).fill("/settings/billing?email=seats&count=2"));
  });

  it("keeps the address in the field while Send is pressed", async () => {
    mockOrg();
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test");
    const send = dialog.getByRole("button", { name: /^Send/ });
    // The browser then moves no focus, so nothing leaves the field.
    expect(fireEvent.mouseDown(send)).toBe(false);
  });

  it("tries one again at a time, and can't be left meanwhile", async () => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    let tries = 0;
    mockOrg({ plan: { ...TEAM_PLAN, seats: 4, seats_in_use: 2 } });
    server.use(
      http.post("*/api/orgs/:orgId/invitations", async ({ request }) => {
        const { email } = (await request.json()) as Sent;
        tries += 1;
        if (tries <= 2) return refuse(409, "Try later.");
        await held;
        return HttpResponse.json(made(email));
      }),
    );
    const dialog = await openInvite();
    await userEvent.type(
      field(dialog),
      "hana@acme.test ravi@acme.test lin@acme.test omar@acme.test zoe@acme.test ",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Send 2 invitations" }),
    );
    const askForSeats = () =>
      dialog.queryByRole("link", { name: "Ask for more seats" });
    try {
      // One seat short once the two that failed gave theirs back.
      await dialog.findByRole("link", { name: "Ask for more seats" });
      const [first] = dialog.getAllByRole("button", { name: "Try again" });
      await userEvent.click(first);
      await waitFor(() =>
        dialog
          .getAllByRole<HTMLButtonElement>("button", { name: "Try again" })
          .forEach((button) => expect(button.disabled).toBe(true)),
      );
      expect(askForSeats()).toBeNull();
      expect(dialog.queryByRole("button", { name: "Close" })).toBeNull();
    } finally {
      answer();
    }
    await screen.findByRole("dialog", { name: "1 sent, 4 not sent" });
    expect(askForSeats()).not.toBeNull();
    expect(tries).toBe(3);
  });

  it("names the hourly limit, and offers no second try at once", async () => {
    mockOrg();
    serveInvitations(() =>
      refuse(429, "Rate limit exceeded (60 requests per 3600s)."),
    );
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await screen.findByRole("dialog", { name: "None were sent" });
    expect(results(dialog)).toEqual([
      "hana@acme.testNot sent. Acme Inc has sent 60 invitations this hour. Try again later.",
    ]);
  });

  it("tries nobody else once the hourly limit is reached, and takes nothing back", async () => {
    mockOrg({ orgInvitations: [LAPSED] });
    const requests = serveInvitations(() =>
      refuse(429, "Rate limit exceeded (60 requests per 3600s)."),
    );
    const dialog = await openInvite();
    await userEvent.type(field(dialog), `hana@acme.test ${LAPSED.email} `);
    await userEvent.click(
      dialog.getByRole("button", { name: "Send 2 invitations" }),
    );
    await screen.findByRole("dialog", { name: "None were sent" });
    expect(results(dialog)).toEqual(
      ["hana@acme.test", LAPSED.email].map(
        (email) =>
          `${email}Not sent. Acme Inc has sent 60 invitations this hour. Try again later.`,
      ),
    );
    expect(requests).toEqual([{ email: "hana@acme.test", ...AS_MEMBER }]);
  });

  it("starts over for more people", async () => {
    mockOrg();
    serveInvitations();
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await userEvent.click(
      await dialog.findByRole("button", { name: "Invite more people" }),
    );
    expect(field(dialog).value).toBe("");
    expect(dialog.queryByRole("list", { name: "Email addresses" })).toBeNull();
  });
});

describe("The address of the invite dialog", () => {
  beforeEach(() => {
    address.params = "invite=1";
    window.history.replaceState(null, "", "/settings/organization?invite=1");
  });
  afterEach(() => {
    address.params = "tab=members";
    window.history.replaceState(null, "", "/");
  });

  it.each([
    ["invite=1", "", ""],
    ["tab=members&invite=1", "tab=members", "?tab=members"],
  ])(
    "opens it once from ?%s, and leaves the rest",
    async (asked, left, search) => {
      address.params = asked;
      window.history.replaceState(null, "", `/settings/organization?${asked}`);
      mockOrg();
      const { rerender } = render(<OrganizationSettingsPage />);
      const dialog = within(
        await screen.findByRole("dialog", { name: /^Invite people/ }),
      );
      expect(window.location.search).toBe(search);
      expect(field(dialog)).toBeDefined();

      await userEvent.click(dialog.getByRole("button", { name: "Close" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      address.params = left;
      rerender(<OrganizationSettingsPage />);
      expect(screen.queryByRole("dialog")).toBeNull();
    },
  );

  it.each([
    ["somebody who may not invite", { members: membersViewedAs(PLAIN_MEMBER) }],
    [
      "an owner without a free seat",
      { plan: { ...TEAM_PLAN, seats: 2, seats_in_use: 2 } },
    ],
  ])("shows %s the list", async (_, org) => {
    mockOrg(org);
    render(<OrganizationSettingsPage />);
    expect(await screen.findByTestId("org-members-section")).toBeDefined();
    await waitFor(() => expect(window.location.search).toBe(""));
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("An invitation's link", () => {
  it("is copied from the result, and never put on the page's address", async () => {
    const user = userEvent.setup();
    mockOrg();
    serveInvitations();
    const dialog = await openInvite();
    await user.type(field(dialog), "hana@acme.test ");
    await user.click(dialog.getByRole("button", { name: "Send invitation" }));
    await user.click(await dialog.findByRole("button", { name: "Copy link" }));

    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Invitation link copied" }),
      ),
    );
    expect(await navigator.clipboard.readText()).toBe(
      linkFor("hana@acme.test"),
    );
    expect(window.location.href).not.toContain("invite");
    expect(JSON.stringify({ ...window.localStorage })).not.toContain("invite/");
  });

  it("is handed to a phone's own share sheet, and copied when that fails", async () => {
    const width = window.innerWidth;
    window.innerWidth = 390;
    const share = vi.fn<(data: ShareData) => Promise<void>>();
    Object.defineProperty(navigator, "share", {
      configurable: true,
      value: share,
    });
    try {
      const user = userEvent.setup();
      await navigator.clipboard.writeText("");
      mockOrg();
      serveInvitations();
      const dialog = await openInvite();
      field(dialog).focus();
      await user.keyboard("hana@acme.test ");
      // The drawer's own drag handling can't take jsdom's pointer events.
      fireEvent.click(dialog.getByRole("button", { name: "Send invitation" }));

      share.mockRejectedValueOnce(new DOMException("Closed", "AbortError"));
      const button = await dialog.findByRole("button", { name: "Share link" });
      expect(dialog.queryByRole("button", { name: "Copy link" })).toBeNull();
      fireEvent.click(button);
      expect(share).toHaveBeenCalledWith({
        text: "Your invitation to Acme Inc on AutoGPT. It is open until Tue, Dec 29.",
        url: linkFor("hana@acme.test"),
      });
      await waitFor(() => expect(share.mock.settledResults).toHaveLength(1));
      expect(await navigator.clipboard.readText()).toBe("");

      share.mockRejectedValueOnce(new Error("Can't share"));
      fireEvent.click(button);
      await waitFor(async () =>
        expect(await navigator.clipboard.readText()).toBe(
          linkFor("hana@acme.test"),
        ),
      );
    } finally {
      window.innerWidth = width;
      Reflect.deleteProperty(navigator, "share");
    }
  });

  it("is shown among several results when it can't be copied", async () => {
    const user = userEvent.setup();
    mockOrg();
    serveInvitations((email) =>
      made(email, { email_sent: email !== "kim@acme.test" }),
    );
    const dialog = await openInvite();
    await user.type(field(dialog), "hana@acme.test kim@acme.test ");
    await user.click(
      dialog.getByRole("button", { name: "Send 2 invitations" }),
    );

    vi.spyOn(navigator.clipboard, "writeText").mockRejectedValueOnce(
      new Error("Not allowed"),
    );
    const kim = within(
      (await dialog.findByText("kim@acme.test")).closest("li")!,
    );
    await user.click(kim.getByRole("button", { name: "Copy link" }));

    const link = await kim.findByText(linkFor("kim@acme.test"));
    expect(link.closest(".ph-no-capture")).not.toBeNull();
    expect(dialog.queryByText(linkFor("hana@acme.test"))).toBeNull();
  });

  it("is shown when the only email didn't go", async () => {
    mockOrg();
    serveInvitations((email) =>
      made(email, { email_sent: false, join_url: null }),
    );
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await screen.findByRole("dialog", { name: "We couldn't email this one" });
    expect(
      dialog.getByText(
        "The invitation to hana@acme.test is ready and holds a seat, but no email went out. Send them this link yourself.",
      ),
    ).toBeDefined();
    const link = dialog.getByText(
      `${window.location.origin}/org/invite/token-hana@acme.test`,
    );
    expect(link.closest(".ph-no-capture")).not.toBeNull();
    expect(results(dialog)).toEqual([
      "Only hana@acme.test can use it",
      "It works until Tue, Dec 29",
      "This is the only time it is shown",
    ]);
  });

  it("speaks of no seat where payments are off", async () => {
    mockOrg({
      plan: {
        ...TEAM_PLAN,
        state: "not_required",
        seats: null,
        seats_in_use: null,
      },
    });
    serveInvitations((email) => made(email, { email_sent: false }));
    const dialog = await openInvite();
    await userEvent.type(field(dialog), "hana@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    expect(
      await dialog.findByText(
        "The invitation to hana@acme.test is ready, but no email went out. Send them this link yourself.",
      ),
    ).toBeDefined();
  });

  it("is gone from the browser's memory once the dialog has closed", async () => {
    mockOrg();
    serveInvitations((email) => made(email, { email_sent: false }));
    const queryClient = new QueryClient();
    const dialog = await openInvite({ queryClient });
    await userEvent.type(field(dialog), "hana@acme.test ");
    await userEvent.click(
      dialog.getByRole("button", { name: "Send invitation" }),
    );
    await dialog.findByText(linkFor("hana@acme.test"));
    const kept = () =>
      JSON.stringify(
        queryClient
          .getMutationCache()
          .getAll()
          .map((mutation) => mutation.state.data),
      );
    expect(kept()).toContain(linkFor("hana@acme.test"));

    await userEvent.click(dialog.getByRole("button", { name: "Done" }));
    await waitFor(() =>
      expect(kept()).not.toContain(linkFor("hana@acme.test")),
    );
    expect(document.body.textContent).not.toContain("org/invite");
  });
});

const HOLDS_ONE = "Holds 1 of your 15 seats until then";
const HOLDS_NONE = "Holds no seat now";

describe("An invitation, opened", () => {
  it("shows where a waiting one stands, and sends it again", async () => {
    const asked: string[] = [];
    mockOrg({
      orgInvitations: [MEI],
      plan: { ...TEAM_PLAN, seats_in_use: 3 },
    });
    server.use(
      getGetV2ListWorkspacesMockHandler([DEFAULT_TEAM, MARKETING_TEAM]),
      getPostV2ResendInvitationMockHandler(({ request }) => {
        asked.push(new URL(request.url).pathname);
        return made(MEI.email);
      }),
    );
    const panel = await openInvitation(MEI.email);
    expect(
      screen.getByRole("dialog", {
        description: "Invited Mon, Dec 21 as a member",
      }),
    ).toBeDefined();
    expect(results(panel)).toEqual([
      "Open until Sun, Dec 27",
      "Holds 1 of your 15 seats until then",
      "Joins General and Marketing",
    ]);
    expect(
      panel.getByText(
        "Sending it again emails a new link that works until Tue, Dec 29. The link they have now stops working.",
      ),
    ).toBeDefined();

    await userEvent.click(panel.getByRole("button", { name: "Send again" }));
    const sent = within(
      await screen.findByRole("dialog", { name: "New invitation sent" }),
    );
    expect(asked[0]).toContain(`/invitations/${MEI.id}/resend`);
    expect(sent.getByText(linkFor(MEI.email))).toBeDefined();
    expect(
      sent.getByText(
        "Only mei@acme.test can use it, until Tue, Dec 29. This is the only time it is shown.",
      ),
    ).toBeDefined();
  });

  it.each([
    ["two days before its last day", "2026-12-25", "Open until Sun, Dec 27"],
    ["the day before its last day", "2026-12-26", "Ends tomorrow, Sun, Dec 27"],
    ["on its last day", "2026-12-27", "Ends today, Sun, Dec 27"],
    ["after its last day", "2026-12-28", "Open until Mon, Dec 28, 4:00 PM"],
  ])("says how long it is open %s", async (_, day, line) => {
    vi.setSystemTime(new Date(`${day}T10:00:00Z`));
    mockOrg({ orgInvitations: [MEI] });
    const panel = await openInvitation(MEI.email);
    expect(results(panel)[0]).toBe(line);
  });

  it("stays open while a new link is on its way", async () => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    mockOrg({ orgInvitations: [MEI] });
    server.use(
      getPostV2ResendInvitationMockHandler(async () => {
        await held;
        return made(MEI.email);
      }),
    );
    const panel = await openInvitation(MEI.email);
    try {
      await userEvent.click(panel.getByRole("button", { name: "Send again" }));
      await userEvent.click(panel.getByRole("button", { name: "Close" }));
      await userEvent.keyboard("{Escape}");
    } finally {
      answer();
    }
    const sent = within(
      await screen.findByRole("dialog", { name: "New invitation sent" }),
    );
    expect(sent.getByText(linkFor(MEI.email))).toBeDefined();
    await userEvent.click(sent.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("takes a waiting one back, which frees its seat", async () => {
    let rows = [MEI];
    mockOrg({ plan: { ...TEAM_PLAN, seats_in_use: 3 } });
    server.use(
      getGetV2ListPendingInvitationsMockHandler(() => rows),
      getDeleteV2RevokeInvitationMockHandler(() => {
        rows = [];
      }),
    );
    const panel = await openInvitation(MEI.email);
    await userEvent.click(
      panel.getByRole("button", { name: "Take back the invitation" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Invitation to mei@acme.test taken back",
          description: "A seat is free again.",
        }),
      ),
    );
    await waitFor(() => expect(screen.queryByText("mei@acme.test")).toBeNull());
  });

  it("closes only its own panel once it is taken back", async () => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    mockOrg({ orgInvitations: [MEI, LAPSED] });
    server.use(
      getDeleteV2RevokeInvitationMockHandler(async () => {
        await held;
      }),
    );
    const panel = await openInvitation(MEI.email);
    let other;
    try {
      await userEvent.click(
        panel.getByRole("button", { name: "Take back the invitation" }),
      );
      await userEvent.click(panel.getByRole("button", { name: "Close" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      await userEvent.click(
        screen.getByRole("button", { name: new RegExp(`^${LAPSED.email}`) }),
      );
      other = await screen.findByRole("dialog", { name: LAPSED.email });
    } finally {
      answer();
    }
    await waitFor(() => expect(toastSpy).toHaveBeenCalled());
    expect(other.getAttribute("data-state")).toBe("open");
  });

  it("sends an expired one again for a free seat, or takes it off the list", async () => {
    mockOrg({
      orgInvitations: [LAPSED_BILLING],
      plan: { ...TEAM_PLAN, seats: 3, seats_in_use: 2 },
    });
    server.use(getDeleteV2RevokeInvitationMockHandler());
    const panel = await openInvitation(LAPSED.email);
    expect(results(panel)).toEqual([
      "Expired Mon, Dec 21, after 7 days with no answer",
      "Holds no seat now",
      "They must confirm their email address to accept",
    ]);
    expect(
      panel.getByText(
        "Sending it again emails a new link that works until Tue, Dec 29, and takes your last free seat.",
      ),
    ).toBeDefined();
    await userEvent.click(
      panel.getByRole("button", { name: "Remove from the list" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Removed books@acme.test from the list",
          description: undefined,
        }),
      ),
    );
  });

  it("can't send an expired one again without a free seat", async () => {
    mockOrg({
      orgInvitations: [LAPSED],
      plan: { ...TEAM_PLAN, seats: 2, seats_in_use: 2 },
    });
    const panel = await openInvitation(LAPSED.email);
    expect(panel.getByText("No seat is free.")).toBeDefined();
    expect(
      panel.getByRole<HTMLButtonElement>("button", { name: "Send again" })
        .disabled,
    ).toBe(true);
  });

  it("starts its sentence with the role of an owner without a name", async () => {
    const [owner, ...others] = membersViewedAs(BILLING_MEMBER);
    mockOrg({
      members: [{ ...owner, name: null }, ...others],
      orgInvitations: [MEI],
    });
    const panel = await openInvitation(MEI.email);
    expect(
      panel.getByText("The owner can send it again or take it back."),
    ).toBeDefined();
  });

  it("says that nobody can join while the plan has ended", async () => {
    mockOrg({
      orgInvitations: [MEI],
      plan: { ...TEAM_PLAN, state: "ended", seats: null, seats_in_use: null },
    });
    const panel = await openInvitation(MEI.email);
    expect(results(panel)[0]).toBe(
      "Can't join until Acme Inc's plan is renewed",
    );
    expect(
      panel.getByText(
        "Sending it again emails a new link, but they still can't join until the plan is renewed.",
      ),
    ).toBeDefined();
  });

  it.each([
    [
      "a waiting one",
      MEI,
      [ADMIN_MEMBER],
      "Olivia and the admins can send it again or take it back.",
      HOLDS_ONE,
    ],
    [
      "a waiting one, where only the owner invites",
      MEI,
      [],
      "Olivia can send it again or take it back.",
      HOLDS_ONE,
    ],
    [
      "an expired one",
      LAPSED,
      [ADMIN_MEMBER],
      "Olivia and the admins can send it again.",
      HOLDS_NONE,
    ],
    [
      "a waiting one that gives a role",
      { ...MEI, is_admin: true },
      [ADMIN_MEMBER],
      "Only Olivia can send this again or take it back, because it gives a role.",
      HOLDS_ONE,
    ],
    [
      "an expired one that gives a role",
      LAPSED_BILLING,
      [ADMIN_MEMBER],
      "Only Olivia can send this again, because it gives a role.",
      HOLDS_NONE,
    ],
  ])(
    "lets a billing manager only read %s",
    async (_, opened, admins, line, seat) => {
      mockOrg({
        members: membersViewedAs(BILLING_MEMBER, admins),
        orgInvitations: [opened],
      });
      const panel = await openInvitation(opened.email);
      expect(panel.getByText(line)).toBeDefined();
      expect(await panel.findByText(seat)).toBeDefined();
      expect(
        panel.getAllByRole("button").map((button) => button.textContent),
      ).toEqual(["Close"]);
    },
  );

  it("names the day it was sent again", async () => {
    mockOrg({
      orgInvitations: [
        { ...MEI, created_at: new Date("2026-12-14T16:00:00Z") },
      ],
    });
    await openInvitation(MEI.email);
    expect(
      screen.getByRole("dialog", {
        description: "Invited Mon, Dec 14, sent again Mon, Dec 21",
      }),
    ).toBeDefined();
  });

  it.each([
    ["3 requests", "Sent 3 times in the last hour. Try again later."],
    [
      "60 requests",
      "Acme Inc has sent 60 invitations this hour. Try again later.",
    ],
  ])("says which limit of %s was reached", async (limit, text) => {
    mockOrg({ orgInvitations: [MEI] });
    server.use(
      http.post("*/api/orgs/:orgId/invitations/:id/resend", () =>
        refuse(429, `Rate limit exceeded (${limit} per 3600s).`),
      ),
    );
    const panel = await openInvitation(MEI.email);
    await userEvent.click(panel.getByRole("button", { name: "Send again" }));
    expect((await panel.findByRole("alert")).textContent).toBe(text);
  });

  it.each([
    [
      { ...MEI, is_admin: true },
      "Only Olivia can send this again or take it back, because it gives a role.",
    ],
    [
      LAPSED_BILLING,
      "Only Olivia can send this again, because it gives a role.",
    ],
  ])("leaves one that gives a role to the owner", async (row, text) => {
    mockOrg({
      members: membersViewedAs(ADMIN_MEMBER),
      orgInvitations: [row],
    });
    const panel = await openInvitation(row.email);
    expect(panel.getByText(text)).toBeDefined();
    expect(panel.queryByRole("button", { name: "Send again" })).toBeNull();
    expect(
      panel.queryByRole("button", { name: /^(Take back|Remove)/ }),
    ).toBeNull();
  });
});
