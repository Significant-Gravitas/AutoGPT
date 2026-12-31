import {
  getDeleteV2RemoveMemberFromOrganizationMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspacesMockHandler,
  getPatchV2UpdateMemberRoleMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { server } from "@/mocks/mock-server";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  ADMIN_BILLING_MEMBER,
  ADMIN_MEMBER,
  BILLING_MEMBER,
  DEFAULT_TEAM,
  ENGINEERING_TEAM,
  MARKETING_TEAM,
  OWNER_MEMBER,
  PLAIN_MEMBER,
  TEAM_ORG,
  TEAM_PLAN,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
} from "./fixtures";

const toastSpy = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useSearchParams: () => new URLSearchParams({ tab: "members" }),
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

const EVERYONE = [
  OWNER_MEMBER,
  ADMIN_BILLING_MEMBER,
  ADMIN_MEMBER,
  BILLING_MEMBER,
  PLAIN_MEMBER,
];

async function open(name: string) {
  const row = await screen.findByRole("button", {
    name: new RegExp(`^${name}`),
  });
  await userEvent.click(row);
  return within(await screen.findByRole("dialog"));
}

async function askToRemove(name: string) {
  const panel = await open(name);
  await userEvent.click(
    panel.getByRole("button", { name: `Remove ${name} from Acme Inc` }),
  );
  return within(
    await screen.findByRole("dialog", {
      name: new RegExp(`^Remove ${name}\\?`),
    }),
  );
}

beforeEach(() => {
  toastSpy.mockClear();
  window.localStorage.clear();
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  seedActiveOrg(TEAM_ORG);
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("The owner opens a person", () => {
  it("reads what each role can do, with the person's own chosen", async () => {
    mockOrg({ members: EVERYONE });
    render(<OrganizationSettingsPage />);
    const panel = await open("Billy");

    expect(
      screen.getByRole("dialog", {
        name: "Billy",
        description: "billy@acme.test · Joined Jan 1, 2026",
      }),
    ).toBeDefined();
    const roles = panel.getAllByRole<HTMLInputElement>("radio");
    expect(
      roles.map((role) => [role.labels?.[0].textContent, role.checked]),
    ).toEqual([
      [
        "MemberChats, workflows and files in their teams. Can't manage people, teams or billing.",
        false,
      ],
      [
        "Billing managerA member who also sees the plan, seats, credits and all spend. Can't manage people or teams.",
        true,
      ],
      [
        "AdminA member who also invites people, removes members and manages every team. Can't change roles or see credits.",
        false,
      ],
      [
        "Admin & billingAn admin who also sees credits. Can't change roles.",
        false,
      ],
    ]);
  });

  it.each([
    ["Member", "a member", { is_admin: false, is_billing_manager: false }],
    [
      "Billing manager",
      "a billing manager",
      { is_admin: false, is_billing_manager: true },
    ],
    [
      "Admin & billing",
      "an admin and billing manager",
      { is_admin: true, is_billing_manager: true },
    ],
  ])(
    "makes an admin %s only once the button is pressed",
    async (label, named, flags) => {
      const sent: unknown[] = [];
      let members: OrgMemberResponse[] = [OWNER_MEMBER, ADMIN_MEMBER];
      mockOrg();
      server.use(
        getGetV2ListOrganizationMembersMockHandler(() => members),
        getPatchV2UpdateMemberRoleMockHandler(async ({ request }) => {
          sent.push(await request.json());
          members = [OWNER_MEMBER, { ...ADMIN_MEMBER, ...flags }];
          return members[1];
        }),
      );
      render(<OrganizationSettingsPage />);
      const panel = await open("Adam");

      await userEvent.click(panel.getByRole("radio", { name: label }));
      expect(sent).toEqual([]);
      expect(panel.queryByRole("button", { name: /^Remove/ })).toBeNull();
      expect(
        panel.getByRole("button", { name: "Keep as admin" }),
      ).toBeDefined();

      await userEvent.click(
        panel.getByRole("button", { name: `Make Adam ${named}` }),
      );
      await waitFor(() => expect(sent).toEqual([flags]));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: `Adam is now ${named}` }),
      );
      const row = await screen.findByRole("button", { name: /^Adam/ });
      expect(row.textContent).toContain(label);
    },
  );

  it("shows the new role in the list before the list is read again", async () => {
    let read = () => {};
    const again = new Promise<void>((resolve) => (read = resolve));
    let isSaved = false;
    mockOrg();
    server.use(
      http.get("*/api/orgs/:orgId/members", async () => {
        if (isSaved) await again;
        return HttpResponse.json([OWNER_MEMBER, ADMIN_MEMBER]);
      }),
      getPatchV2UpdateMemberRoleMockHandler(() => {
        isSaved = true;
        return { ...ADMIN_MEMBER, is_admin: false };
      }),
    );
    render(<OrganizationSettingsPage />);
    const panel = await open("Adam");
    await userEvent.click(panel.getByRole("radio", { name: "Member" }));
    try {
      await userEvent.click(
        panel.getByRole("button", { name: "Make Adam a member" }),
      );
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      const row = await screen.findByRole("button", { name: /^Adam/ });
      expect(row.textContent).toContain("Member");
      expect(row.textContent).not.toContain("Admin");
    } finally {
      read();
    }
  });

  it("names a long address once, and says they after that", async () => {
    const email = "maximiliana.featherstonehaugh@acme.test";
    mockOrg({
      members: [OWNER_MEMBER, { ...PLAIN_MEMBER, name: null, email }],
    });
    render(<OrganizationSettingsPage />);
    const panel = await open("maximiliana");
    await userEvent.click(panel.getByRole("radio", { name: "Admin" }));
    expect(
      panel.getByRole("button", { name: "Make them an admin" }),
    ).toBeDefined();
    await userEvent.click(
      panel.getByRole("button", { name: "Keep as member" }),
    );
    await userEvent.click(
      panel.getByRole("button", { name: "Remove them from Acme Inc" }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: `Remove ${email}?` }),
    );
    expect(dialog.getAllByText(new RegExp(email))).toHaveLength(1);
    expect(
      dialog.getByText(
        "They lose access to Acme Inc right away. This can't be undone.",
      ),
    ).toBeDefined();
    expect(
      dialog.getAllByRole("listitem").map((line) => line.textContent),
    ).toEqual([
      "Their chats and filesDeleted",
      "Their runs, schedules, triggers and templatesDeleted",
      "Their own expertsDeleted",
      "Their own connections and API keysAnything built on the keys stops working.Deleted",
      "Workflows only they can openTheir Marketplace listings go too.Deleted",
      "Workflows other people here useHanded to you or a teammateKept",
    ]);
    expect(
      await dialog.findByText(
        "This frees a seat: 1 of 15 will be taken. They keep their own AutoGPT account and aren't told by email.",
      ),
    ).toBeDefined();
    expect(dialog.getByRole("button", { name: "Keep them" })).toBeDefined();
    expect(dialog.getByRole("button", { name: "Remove them" })).toBeDefined();
  });

  it.each([
    [PLAIN_MEMBER, "They are a member, like you."],
    [BILLING_MEMBER, "They look after seats, credits and what things cost."],
    [OWNER_MEMBER, /^They own Acme Inc\. Ask about roles/],
  ])("says they to a member too", async (member, sentence) => {
    const long = {
      ...member,
      user_id: "user-long",
      name: null,
      email: "maximiliana.featherstonehaugh@acme.test",
    };
    const [owner, viewer] = membersViewedAs(PLAIN_MEMBER);
    mockOrg({
      members: member.is_owner ? [long, viewer] : [owner, long, viewer],
    });
    render(<OrganizationSettingsPage />);
    const panel = await open("maximiliana");
    expect(panel.getByText(sentence)).toBeDefined();
    expect(panel.getByRole("link", { name: "Email them" })).toBeDefined();
  });

  it("follows a role that is changed elsewhere while nothing is chosen", async () => {
    let bob = PLAIN_MEMBER;
    mockOrg();
    server.use(
      getGetV2ListOrganizationMembersMockHandler(() => [OWNER_MEMBER, bob]),
    );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    render(<OrganizationSettingsPage />, { queryClient });
    const panel = await open("Bob");
    bob = { ...PLAIN_MEMBER, is_admin: true };
    await act(() => queryClient.invalidateQueries());

    await waitFor(() =>
      expect(
        panel.getByRole<HTMLInputElement>("radio", { name: "Admin" }).checked,
      ).toBe(true),
    );
    expect(panel.queryByRole("button", { name: /^Make Bob a/ })).toBeNull();
    expect(
      panel.getByRole("button", { name: "Remove Bob from Acme Inc" }),
    ).toBeDefined();
  });

  it("keeps the old role when told to", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");
    await userEvent.click(panel.getByRole("radio", { name: "Admin" }));
    await userEvent.click(
      panel.getByRole("button", { name: "Keep as member" }),
    );

    expect(
      panel.getByRole<HTMLInputElement>("radio", { name: "Member" }).checked,
    ).toBe(true);
    expect(
      panel.getByRole("button", { name: "Remove Bob from Acme Inc" }),
    ).toBeDefined();
  });

  it("stays on the choice when it can't be saved, and says why", async () => {
    mockOrg();
    server.use(
      http.patch("*/api/orgs/:orgId/members/:uid", () =>
        HttpResponse.json({ detail: "Not allowed" }, { status: 403 }),
      ),
    );
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");
    await userEvent.click(panel.getByRole("radio", { name: "Admin" }));
    await userEvent.click(
      panel.getByRole("button", { name: "Make Bob an admin" }),
    );

    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Couldn't change Bob's role",
          description: "Not allowed",
        }),
      ),
    );
    expect(
      panel.getByRole("button", { name: "Make Bob an admin" }),
    ).toBeDefined();
  });

  it("leaves another person's panel alone when an earlier change is saved", async () => {
    let save = () => {};
    const saved = new Promise<void>((resolve) => (save = resolve));
    mockOrg({ members: [OWNER_MEMBER, ADMIN_MEMBER, PLAIN_MEMBER] });
    server.use(
      getPatchV2UpdateMemberRoleMockHandler(async () => {
        await saved;
        return { ...PLAIN_MEMBER, is_billing_manager: true };
      }),
    );
    render(<OrganizationSettingsPage />);
    let adam;
    try {
      const bob = await open("Bob");
      await userEvent.click(
        bob.getByRole("radio", { name: "Billing manager" }),
      );
      await userEvent.click(
        bob.getByRole("button", { name: "Make Bob a billing manager" }),
      );
      await userEvent.click(bob.getByRole("button", { name: "Close" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

      adam = await open("Adam");
      await userEvent.click(adam.getByRole("radio", { name: "Member" }));
    } finally {
      save();
    }
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Bob is now a billing manager" }),
      ),
    );
    expect(
      adam.getByRole("button", { name: "Make Adam a member" }),
    ).toBeDefined();
  });

  it("saves two changes of one person's role one after the other", async () => {
    const sent: unknown[] = [];
    let answerFirst = () => {};
    const first = new Promise<void>((resolve) => (answerFirst = resolve));
    mockOrg({ members: EVERYONE });
    server.use(
      http.patch("*/api/orgs/:orgId/members/:uid", async ({ request }) => {
        const flags = (await request.json()) as Partial<OrgMemberResponse>;
        sent.push(flags);
        if (sent.length === 1) await first;
        return HttpResponse.json({ ...BILLING_MEMBER, ...flags });
      }),
    );
    render(<OrganizationSettingsPage />);

    for (const role of ["Admin", "Member"]) {
      const panel = await open("Billy");
      await userEvent.click(panel.getByRole("radio", { name: role }));
      await userEvent.click(panel.getByRole("button", { name: /^Make Billy/ }));
      await userEvent.click(panel.getByRole("button", { name: "Close" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    }
    expect(sent).toHaveLength(1);
    answerFirst();
    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]).toMatchObject({
      is_admin: false,
      is_billing_manager: false,
    });
  });

  it("opens the person in a drawer on a phone", async () => {
    const width = window.innerWidth;
    window.innerWidth = 390;
    try {
      mockOrg();
      render(<OrganizationSettingsPage />);
      const panel = await open("Bob");
      expect(
        panel.getByText("bob@acme.test · Joined Jan 1, 2026"),
      ).toBeDefined();
      expect(panel.getAllByRole("radio")).toHaveLength(4);
    } finally {
      window.innerWidth = width;
    }
  });
});

describe("Removing someone", () => {
  it("says what is deleted and what is kept, then removes them", async () => {
    let members = [OWNER_MEMBER, PLAIN_MEMBER];
    const removed: string[] = [];
    mockOrg({ plan: { ...TEAM_PLAN, seats: 15, seats_in_use: 14 } });
    server.use(
      getGetV2ListOrganizationMembersMockHandler(() => members),
      getDeleteV2RemoveMemberFromOrganizationMockHandler(({ request }) => {
        removed.push(new URL(request.url).pathname);
        members = [OWNER_MEMBER];
      }),
    );
    render(<OrganizationSettingsPage />);
    const dialog = await askToRemove("Bob");

    expect(dialog.getByText("bob@acme.test")).toBeDefined();
    expect(
      dialog.getByText(
        "Bob loses access to Acme Inc right away. This can't be undone.",
      ),
    ).toBeDefined();
    expect(
      dialog.getAllByRole("listitem").map((line) => line.textContent),
    ).toEqual([
      "Bob's chats and filesDeleted",
      "Bob's runs, schedules, triggers and templatesDeleted",
      "Bob's own expertsDeleted",
      "Bob's own connections and API keysAnything built on the keys stops working.Deleted",
      "Workflows only Bob can openTheir Marketplace listings go too.Deleted",
      "Workflows other people here useHanded to you or a teammateKept",
    ]);
    expect(
      await dialog.findByText(
        "This frees a seat: 13 of 15 will be taken. Bob keeps their own AutoGPT account and isn't told by email.",
      ),
    ).toBeDefined();

    await userEvent.click(dialog.getByRole("button", { name: "Remove Bob" }));
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Removed Bob" }),
      ),
    );
    expect(removed).toEqual([
      expect.stringMatching(/\/api\/orgs\/org-company\/members\/user-member$/),
    ]);
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /^Bob/ })).toBeNull(),
    );
    expect(screen.queryByRole("dialog")).toBeNull();
    // Bob's row is gone, so whoever uses the keyboard goes on from the top.
    await waitFor(() => expect(document.activeElement?.id).toBe("org-members"));
  });

  const IN_DAYS = (days: number) => new Date(Date.now() + days * 86_400_000);

  function sent(email: string, by: string, days = 3): InvitationResponse {
    return {
      id: `invite-${email}`,
      email,
      is_admin: false,
      is_billing_manager: false,
      team_ids: [],
      created_at: IN_DAYS(-4),
      expires_at: IN_DAYS(days),
      invited_by_user_id: by,
    };
  }

  it.each([
    ["Adam", ADMIN_MEMBER, true],
    ["Bob", PLAIN_MEMBER, false],
  ])(
    "counts the seats that %s's open invitations give back",
    async (name, member, isAdmin) => {
      mockOrg({
        members: [OWNER_MEMBER, { ...member, is_admin: isAdmin }],
        plan: { ...TEAM_PLAN, seats: 15, seats_in_use: 14 },
        orgInvitations: [
          sent("one@acme.test", member.user_id),
          sent("two@acme.test", member.user_id),
          sent("gone@acme.test", member.user_id, -1),
          sent(member.email.toUpperCase(), member.user_id),
          sent("other@acme.test", OWNER_MEMBER.user_id),
        ],
      });
      render(<OrganizationSettingsPage />);
      const dialog = await askToRemove(name);

      expect(
        await dialog.findByText(
          `This frees 4 seats: 10 of 15 will be taken. ${name} keeps their own AutoGPT account and isn't told by email.`,
        ),
      ).toBeDefined();
      expect(
        dialog.getByText(`Invitations ${name} sent that nobody has accepted`),
      ).toBeDefined();
    },
  );

  it("counts an invitation to the person's own address, without a line for it", async () => {
    mockOrg({
      members: [OWNER_MEMBER, ADMIN_MEMBER],
      plan: { ...TEAM_PLAN, seats: 15, seats_in_use: 14 },
      orgInvitations: [sent(ADMIN_MEMBER.email, OWNER_MEMBER.user_id)],
    });
    render(<OrganizationSettingsPage />);
    const dialog = await askToRemove("Adam");
    expect(
      await dialog.findByText(/^This frees 2 seats: 12 of 15 will be taken\./),
    ).toBeDefined();
    expect(dialog.queryByText(/nvitations Adam sent/)).toBeNull();
  });

  it.each([
    ["Adam", ADMIN_MEMBER],
    ["Bob", PLAIN_MEMBER],
  ])(
    "names no number while %s's invitations aren't known",
    async (name, member) => {
      mockOrg({
        members: [OWNER_MEMBER, member],
        plan: { ...TEAM_PLAN, seats: 15, seats_in_use: 14 },
      });
      server.use(
        http.get("*/api/orgs/:orgId/invitations", () =>
          HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
      );
      render(<OrganizationSettingsPage />);
      const dialog = await askToRemove(name);

      expect(
        dialog.getByText(
          `Any invitations ${name} sent that nobody has accepted`,
        ),
      ).toBeDefined();
      expect(
        await dialog.findByText(
          `This frees ${name}'s seat, and one more for each invitation taken back. ${name} keeps their own AutoGPT account and isn't told by email.`,
        ),
      ).toBeDefined();
    },
  );

  it("leaves the seats out once the plan has ended", async () => {
    mockOrg({
      plan: { ...TEAM_PLAN, state: "ended", seats: null, seats_in_use: null },
    });
    render(<OrganizationSettingsPage />);
    const dialog = await askToRemove("Bob");
    expect(
      dialog.getByText(
        "Bob keeps their own AutoGPT account and isn't told by email.",
      ),
    ).toBeDefined();
  });

  it("shows the refusal while the team is still being looked for", async () => {
    let find = () => {};
    const found = new Promise<void>((resolve) => (find = resolve));
    mockOrg();
    server.use(
      http.get("*/api/orgs/:orgId/workspaces", async ({ request }) => {
        if (new URL(request.url).searchParams.has("detail")) await found;
        return HttpResponse.json([
          {
            ...MARKETING_TEAM,
            admins: [
              {
                user_id: PLAIN_MEMBER.user_id,
                name: "Bob",
                email: "bob@acme.test",
              },
            ],
          },
        ]);
      }),
      http.delete("*/api/orgs/:orgId/members/:uid", () =>
        HttpResponse.json(
          { detail: "They are the last admin of a workspace." },
          { status: 400 },
        ),
      ),
    );
    let dialog;
    try {
      render(<OrganizationSettingsPage />);
      dialog = await askToRemove("Bob");
      await userEvent.click(dialog.getByRole("button", { name: "Remove Bob" }));
      expect((await dialog.findByRole("alert")).textContent).toBe(
        "They are the last admin of a workspace.",
      );
    } finally {
      find();
    }
    expect(
      await dialog.findByText("Bob is the only team admin of Marketing"),
    ).toBeDefined();
  });

  it("removes nobody when they are kept", async () => {
    const removed = vi.fn();
    mockOrg();
    server.use(getDeleteV2RemoveMemberFromOrganizationMockHandler(removed));
    render(<OrganizationSettingsPage />);
    const dialog = await askToRemove("Bob");
    await userEvent.click(dialog.getByRole("button", { name: "Keep Bob" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(removed).not.toHaveBeenCalled();
  });

  it("names somebody in full where a team stands in the way", async () => {
    const bob = { ...PLAIN_MEMBER, name: "Bob Smith" };
    mockOrg({ members: [OWNER_MEMBER, bob] });
    server.use(
      getGetV2ListWorkspacesMockHandler([{ ...MARKETING_TEAM, admins: [bob] }]),
      http.delete("*/api/orgs/:orgId/members/:uid", () =>
        HttpResponse.json(
          { detail: "They are the last admin of a workspace." },
          { status: 400 },
        ),
      ),
    );
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob Smith");
    await userEvent.click(
      panel.getByRole("button", { name: "Remove Bob from Acme Inc" }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: /^Remove Bob Smith\?/ }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Remove Bob" }));

    expect(
      (
        await dialog.findByText("Bob Smith is the only team admin of Marketing")
      ).closest("[role=alert]")?.textContent,
    ).toBe(
      "Bob Smith is the only team admin of MarketingGive Marketing another team admin, then come back and remove Bob Smith. Nothing has been deleted.",
    );
    expect(
      dialog.getByRole("button", { name: "Keep Bob Smith" }),
    ).toBeDefined();
  });

  it("names a long address in the title of what stands in the way", async () => {
    const email = "maximiliana.featherstonehaugh@acme.test";
    const max = { ...PLAIN_MEMBER, name: null, email };
    mockOrg({ members: [OWNER_MEMBER, max] });
    server.use(
      getGetV2ListWorkspacesMockHandler([{ ...MARKETING_TEAM, admins: [max] }]),
      http.delete("*/api/orgs/:orgId/members/:uid", () =>
        HttpResponse.json(
          { detail: "They are the last admin of a workspace." },
          { status: 400 },
        ),
      ),
    );
    render(<OrganizationSettingsPage />);
    const panel = await open("maximiliana");
    await userEvent.click(
      panel.getByRole("button", { name: "Remove them from Acme Inc" }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: `Remove ${email}?` }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Remove them" }));

    expect(
      (
        await dialog.findByText(`${email} is the only team admin of Marketing`)
      ).closest("[role=alert]")?.textContent,
    ).toBe(
      `${email} is the only team admin of MarketingGive Marketing another team admin, then come back and remove them. Nothing has been deleted.`,
    );
    expect(dialog.getByRole("button", { name: "Keep them" })).toBeDefined();
  });

  it("shows the server's reason in the dialog when it fails", async () => {
    mockOrg();
    server.use(
      http.delete("*/api/orgs/:orgId/members/:uid", () =>
        HttpResponse.json(
          {
            detail:
              "This removal didn't finish. Contact support to restore the membership.",
          },
          { status: 503 },
        ),
      ),
    );
    render(<OrganizationSettingsPage />);
    const dialog = await askToRemove("Bob");
    await userEvent.click(dialog.getByRole("button", { name: "Remove Bob" }));

    expect((await dialog.findByRole("alert")).textContent).toBe(
      "This removal didn't finish. Contact support to restore the membership.",
    );
    expect(dialog.getByRole("button", { name: "Remove Bob" })).toBeDefined();
  });

  const bob = {
    user_id: PLAIN_MEMBER.user_id,
    name: "Bob",
    email: PLAIN_MEMBER.email,
  };
  const jane = { ...bob, user_id: OWNER_MEMBER.user_id, name: "Jane" };

  it.each([
    [
      "one team",
      [bob, jane],
      "Bob is the only team admin of MarketingGive Marketing another team admin, then come back and remove Bob. Nothing has been deleted.",
      "Go to Marketing",
      `/teams/${MARKETING_TEAM.id}?tab=members`,
    ],
    [
      "several teams",
      [bob],
      "Bob is the only team admin of Marketing and EngineeringGive them another team admin, then come back and remove Bob. Nothing has been deleted.",
      "Go to All teams",
      "/teams",
    ],
  ])(
    "leads to %s that would be left without a team admin",
    async (_, engineeringAdmins, text, button, href) => {
      mockOrg();
      server.use(
        getGetV2ListWorkspacesMockHandler([
          { ...DEFAULT_TEAM, admins: [bob] },
          { ...MARKETING_TEAM, admins: [bob] },
          { ...ENGINEERING_TEAM, admins: engineeringAdmins },
        ]),
        http.delete("*/api/orgs/:orgId/members/:uid", () =>
          HttpResponse.json(
            {
              detail:
                "Cannot remove this member while they are the last admin of a workspace. Promote another workspace member first.",
            },
            { status: 400 },
          ),
        ),
      );
      render(<OrganizationSettingsPage />);
      const dialog = await askToRemove("Bob");
      await userEvent.click(dialog.getByRole("button", { name: "Remove Bob" }));

      expect((await dialog.findByRole("alert")).textContent).toBe(text);
      expect(
        dialog.getByRole("link", { name: button }).getAttribute("href"),
      ).toBe(href);
      expect(dialog.queryByRole("button", { name: "Remove Bob" })).toBeNull();
      expect(dialog.queryByText("Bob's chats and files")).toBeNull();
    },
  );
});

it.each([
  ["one team", [{ ...MARKETING_TEAM, is_member: false }]],
  [
    "several teams",
    [MARKETING_TEAM, { ...ENGINEERING_TEAM, is_member: false }],
  ],
])("leads whoever isn't in %s to the Teams tab", async (_, teams) => {
  mockOrg();
  server.use(
    getGetV2ListWorkspacesMockHandler(
      teams.map((team) => ({
        ...team,
        admins: [
          {
            user_id: PLAIN_MEMBER.user_id,
            name: "Bob",
            email: "bob@acme.test",
          },
        ],
      })),
    ),
    http.delete("*/api/orgs/:orgId/members/:uid", () =>
      HttpResponse.json(
        { detail: "They are the last admin of a workspace." },
        { status: 400 },
      ),
    ),
  );
  render(<OrganizationSettingsPage />);
  const dialog = await askToRemove("Bob");
  await userEvent.click(dialog.getByRole("button", { name: "Remove Bob" }));
  const link = await dialog.findByRole("link", { name: "Go to Teams" });
  expect(link.getAttribute("href")).toBe("/settings/organization?tab=teams");
});

it("shows another refusal as it is, though the person is a team's only admin", async () => {
  mockOrg();
  server.use(
    getGetV2ListWorkspacesMockHandler([
      {
        ...MARKETING_TEAM,
        admins: [
          {
            user_id: PLAIN_MEMBER.user_id,
            name: "Bob",
            email: "bob@acme.test",
          },
        ],
      },
    ]),
    http.delete("*/api/orgs/:orgId/members/:uid", () =>
      HttpResponse.json(
        { detail: "They would be locked out." },
        { status: 400 },
      ),
    ),
  );
  render(<OrganizationSettingsPage />);
  const dialog = await askToRemove("Bob");
  await userEvent.click(dialog.getByRole("button", { name: "Remove Bob" }));

  expect((await dialog.findByRole("alert")).textContent).toBe(
    "They would be locked out.",
  );
  expect(dialog.queryByRole("link", { name: /^Go to/ })).toBeNull();
});

describe("Focus", () => {
  const rowOfBob = () => screen.getByRole("button", { name: /^Bob/ });

  it("goes back to the row when the panel closes", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);
    await open("Bob");
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(rowOfBob()));
  });

  it("goes back to the row when the removal is called off", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);
    const dialog = await askToRemove("Bob");
    await userEvent.click(dialog.getByRole("button", { name: "Keep Bob" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(rowOfBob()));
  });
});

describe("Everyone else opens a person", () => {
  it("an admin reads a member's role, and may remove them", async () => {
    mockOrg({ members: membersViewedAs(ADMIN_MEMBER, [PLAIN_MEMBER]) });
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");

    expect(panel.queryByRole("radio")).toBeNull();
    expect(panel.getByText("Only Olivia can change roles.")).toBeDefined();
    await userEvent.click(
      panel.getByRole("button", { name: "Remove Bob from Acme Inc" }),
    );
    const dialog = await screen.findByRole("dialog", { name: /^Remove Bob\?/ });
    expect(
      within(dialog).getByText("Handed to Olivia or a teammate"),
    ).toBeDefined();
  });

  it.each([
    ["Billy", "Billing manager"],
    ["Olivia", "Owner"],
  ])("an admin can't remove %s, who has a role", async (name, role) => {
    mockOrg({ members: membersViewedAs(ADMIN_MEMBER, [BILLING_MEMBER]) });
    render(<OrganizationSettingsPage />);
    const panel = await open(name);

    expect(panel.getByText(role)).toBeDefined();
    expect(
      panel.getByText(
        "Only Olivia can change roles or remove someone with a role.",
      ),
    ).toBeDefined();
    expect(panel.queryByRole("button", { name: /^Remove/ })).toBeNull();
  });

  it.each([
    [
      "Olivia",
      "Olivia owns Acme Inc. Ask about roles, the plan, or anything an admin can't do.",
    ],
    [
      "Adam",
      "Adam can invite people, add you to a private team, start a team and remove you from Acme Inc.",
    ],
    [
      "Abby",
      "Abby can invite people, add you to a private team, start a team and remove you from Acme Inc, and looks after seats and credits.",
    ],
    ["Billy", "Billy looks after seats, credits and what things cost."],
    ["Carl", "Carl is a member, like you."],
  ])(
    "a member reads what %s does, and how to reach them",
    async (name, text) => {
      mockOrg({
        members: membersViewedAs(PLAIN_MEMBER, [
          ADMIN_MEMBER,
          ADMIN_BILLING_MEMBER,
          BILLING_MEMBER,
          { ...PLAIN_MEMBER, id: "m-9", user_id: "user-carl", name: "Carl" },
        ]),
      });
      render(<OrganizationSettingsPage />);
      const panel = await open(name);

      expect(panel.getByText(text)).toBeDefined();
      expect(
        panel.getByRole("link", { name: `Email ${name}` }).getAttribute("href"),
      ).toMatch(/^mailto:[a-z]+@acme\.test$/);
      expect(panel.queryByRole("radio")).toBeNull();
      expect(panel.queryByRole("button", { name: /^Remove/ })).toBeNull();
    },
  );

  it("a billing manager isn't told that an admin can remove them", async () => {
    mockOrg({ members: membersViewedAs(BILLING_MEMBER, [ADMIN_MEMBER]) });
    render(<OrganizationSettingsPage />);
    const panel = await open("Adam");
    expect(
      panel.getByText(
        "Adam can invite people, add you to a private team and start a team.",
      ),
    ).toBeDefined();
  });

  it("a member copies someone's address", async () => {
    const user = userEvent.setup();
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER) });
    render(<OrganizationSettingsPage />);
    await user.click(await screen.findByRole("button", { name: /^Olivia/ }));
    await user.click(await screen.findByRole("button", { name: "Copy email" }));

    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Email copied" }),
      ),
    );
    expect(await navigator.clipboard.readText()).toBe("jane@acme.test");
  });
});

describe("Your own row", () => {
  it.each([
    [
      PLAIN_MEMBER,
      "Bob",
      "You're a member",
      "You make and run workflows, chats and files in your teams. Only Olivia can change your role.",
    ],
    [
      ADMIN_MEMBER,
      "Adam",
      "You're an admin",
      "You invite and remove people, manage every team and can rename Acme Inc. Only Olivia can change your role.",
    ],
    [
      BILLING_MEMBER,
      "Billy",
      "You're a billing manager",
      "You see the plan, seats, credits and all spend. Only Olivia can change your role.",
    ],
    [
      ADMIN_BILLING_MEMBER,
      "Abby",
      "You're an admin and billing manager",
      "You invite and remove people, manage every team, can rename Acme Inc and see its credits. Only Olivia can change your role.",
    ],
  ])(
    "%#: says what your own role lets you do",
    async (viewer, name, title, detail) => {
      mockOrg({ members: membersViewedAs(viewer) });
      render(<OrganizationSettingsPage />);
      const panel = await open(name);

      expect(panel.getByText(title)).toBeDefined();
      expect(panel.getByText(detail)).toBeDefined();
      expect(panel.queryByRole("radio")).toBeNull();
      expect(panel.queryByRole("button", { name: /^Remove/ })).toBeNull();
      expect(
        panel
          .queryByRole("link", { name: "Open billing" })
          ?.getAttribute("href"),
      ).toBe(viewer.is_billing_manager ? "/settings/billing" : undefined);
    },
  );

  it("tells the owner they own it", async () => {
    mockOrg();
    render(<OrganizationSettingsPage />);
    const panel = await open("Jane");
    expect(panel.getByText("You own Acme Inc")).toBeDefined();
    expect(panel.queryByRole("radio")).toBeNull();
    const email = await panel.findByRole("link", { name: "email AutoGPT" });
    expect(email.parentElement?.textContent).toBe(
      "To delete Acme Inc, email AutoGPT.",
    );
    expect(email.getAttribute("href")).toBe("/settings/billing?email=delete");
  });

  it("sends the owner to whoever runs the server where payments are off", async () => {
    mockOrg({ plan: { ...TEAM_PLAN, state: "not_required" } });
    render(<OrganizationSettingsPage />);
    const panel = await open("Jane");
    expect(panel.getByText("You own Acme Inc")).toBeDefined();
    expect(
      await panel.findByText(
        "To delete Acme Inc, ask whoever runs this AutoGPT server.",
      ),
    ).toBeDefined();
    expect(panel.queryByRole("link", { name: "email AutoGPT" })).toBeNull();
  });
});
