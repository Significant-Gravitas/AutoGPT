import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { UpdateMemberRequest } from "@/app/api/__generated__/models/updateMemberRequest";
import { server } from "@/mocks/mock-server";
import {
  render,
  renderHook,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useLastSeenOwner } from "../components/MembersSection/useLastSeenOwner";
import OrganizationSettingsPage from "../page";
import {
  ADMIN_BILLING_MEMBER,
  ADMIN_MEMBER,
  BILLING_MEMBER,
  OWNER_MEMBER,
  PLAIN_MEMBER,
  TEAM_ORG,
  TEAM_PLAN,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
} from "./fixtures";

const toastSpy = vi.hoisted(() => vi.fn());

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

const PAYMENTS_OFF = {
  ...TEAM_PLAN,
  state: "not_required" as const,
  seats: null,
  seats_in_use: null,
};

// An organization whose owner changes when the server is told so.
function serveOrg(
  start: OrgMemberResponse[],
  options: Parameters<typeof mockOrg>[0] = {},
) {
  let members = start;
  const handedTo: unknown[] = [];
  const roles: UpdateMemberRequest[] = [];
  mockOrg({ ...options, members });
  server.use(
    getGetV2ListOrganizationMembersMockHandler(() => members),
    http.get("*/api/credits", () => HttpResponse.json({ credits: 217440 })),
    http.post("*/api/orgs/:orgId/transfer-ownership", async ({ request }) => {
      const { new_owner_id: newOwnerId } = (await request.json()) as {
        new_owner_id: string;
      };
      handedTo.push(newOwnerId);
      members = members.map((member) => {
        const isNew = member.user_id === newOwnerId;
        return {
          ...member,
          is_owner: isNew,
          is_admin: member.is_admin || member.is_owner || isNew,
        };
      });
      return HttpResponse.json(null);
    }),
    http.patch(
      "*/api/orgs/:orgId/members/:uid",
      async ({ request, params }) => {
        const change = (await request.json()) as UpdateMemberRequest;
        roles.push(change);
        members = members.map((member) =>
          member.user_id === params.uid
            ? {
                ...member,
                is_admin: change.is_admin ?? member.is_admin,
                is_billing_manager:
                  change.is_billing_manager ?? member.is_billing_manager,
              }
            : member,
        );
        return HttpResponse.json(
          members.find((member) => member.user_id === params.uid),
        );
      },
    ),
  );
  return { handedTo, roles };
}

async function open(name: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: new RegExp(`^${name}`) }),
  );
  return within(await screen.findByRole("dialog"));
}

async function openHandover(name = "Adam") {
  const panel = await open(name);
  await userEvent.click(
    panel.getByRole("button", { name: new RegExp(`^Make ${name} the owner`) }),
  );
  return within(
    await screen.findByRole("dialog", {
      name: `Make ${name} the owner of Acme Inc?`,
    }),
  );
}

async function openLeave(name: string) {
  const panel = await open(name);
  await userEvent.click(panel.getByRole("button", { name: /^Leave Acme Inc/ }));
  return within(
    await screen.findByRole("dialog", { name: "Leaving Acme Inc" }),
  );
}

type Panel = Awaited<ReturnType<typeof open>>;

const lines = (panel: Panel) =>
  panel.getAllByRole("listitem").map((line) => line.textContent);

function mailOf(link: HTMLElement) {
  const [address, query] = (link.getAttribute("href") ?? "").split("?");
  const parts = new URLSearchParams(query.replaceAll("+", "%2B"));
  return {
    to: address.replace("mailto:", ""),
    subject: parts.get("subject"),
    body: parts.get("body")?.replaceAll("\r\n", "\n"),
  };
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

describe("Handing the organization over", () => {
  it("says what changes, and hands nothing over until the button is pressed", async () => {
    const { handedTo } = serveOrg([OWNER_MEMBER, ADMIN_MEMBER]);
    render(<OrganizationSettingsPage />);
    const dialog = await openHandover();

    expect(dialog.getByText("adam@acme.test · Admin")).toBeDefined();
    await dialog.findByText("$2,174.40 today");
    expect(lines(dialog)).toEqual([
      "Changing rolesAnd removing anyone with a roleMoves to Adam",
      "Seeing the credit balance$2,174.40 todayMoves to Adam",
      "Handing Acme Inc overOnly Adam can hand it backMoves to Adam",
      "Managing people and teamsYou stay as an adminKept",
      "Your workflows, chats and filesKept",
    ]);
    expect(
      dialog.getByText(
        "It happens at once. Adam isn't asked, and gets no email from us. You can send a note next.",
      ),
    ).toBeDefined();

    await userEvent.click(dialog.getByRole("button", { name: "Change" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(handedTo).toEqual([]);
  });

  it("keeps the credits in view for an owner who is a billing manager too", async () => {
    serveOrg([{ ...OWNER_MEMBER, is_billing_manager: true }, ADMIN_MEMBER]);
    render(<OrganizationSettingsPage />);
    expect(lines(await openHandover())).toContain(
      "Seeing the credit balanceYou stay a billing managerKept",
    );
  });

  it("speaks of no credits where payments are off", async () => {
    serveOrg([OWNER_MEMBER, ADMIN_MEMBER], { plan: PAYMENTS_OFF });
    render(<OrganizationSettingsPage />);
    const dialog = await openHandover();
    expect(lines(dialog)).toHaveLength(4);
    expect(dialog.queryByText(/credit/)).toBeNull();
  });

  it("changes the page with it, and offers a note to the new owner", async () => {
    const { handedTo } = serveOrg([OWNER_MEMBER, ADMIN_MEMBER, BILLING_MEMBER]);
    const user = userEvent.setup();
    render(<OrganizationSettingsPage />);
    const dialog = await openHandover();
    await user.click(
      dialog.getByRole("button", { name: "Make Adam the owner" }),
    );

    const card = within(
      await screen.findByRole("region", { name: "Adam owns Acme Inc now" }),
    );
    expect(handedTo).toEqual([ADMIN_MEMBER.user_id]);
    expect(
      card.getByText(
        "You're an admin. We don't email Adam about this, so send a note. It says what is now Adam's, and asks to keep you on the credits.",
      ),
    ).toBeDefined();
    expect(
      screen.getByText("You're an admin of Acme Inc. Adam owns it."),
    ).toBeDefined();
    const mail = mailOf(card.getByRole("link", { name: "Send Adam a note" }));
    expect(mail).toEqual({
      to: "adam@acme.test",
      subject: "You own Acme Inc on AutoGPT now",
      body: [
        "Hi Adam,",
        "",
        "I've made you the owner of Acme Inc on AutoGPT. From now on you are the only one who can:",
        "- change people's roles, or remove an admin",
        "- see Acme Inc's credit balance (billing managers can too)",
        "- hand Acme Inc over to someone else",
        "",
        "I'm still here as an admin. If you want me to keep an eye on the credits, make me a billing manager too.",
        "",
        `${window.location.origin}/settings/organization`,
        "",
        "Jane",
      ].join("\n"),
    });

    await user.click(card.getByRole("button", { name: "Copy the note" }));
    expect(await navigator.clipboard.readText()).toBe(
      `${mail.subject}\n\n${mail.body}`,
    );

    await user.click(card.getByRole("button", { name: "Done" }));
    expect(screen.queryByRole("region", { name: /owns Acme/ })).toBeNull();
  });

  it("names a long address once, and says they after that", async () => {
    const email = "maximiliana.featherstonehaugh@acme.test";
    serveOrg([OWNER_MEMBER, { ...ADMIN_MEMBER, name: null, email }]);
    render(<OrganizationSettingsPage />);
    const panel = await open("maximiliana");
    await userEvent.click(
      panel.getByRole("button", { name: /^Make them the owner/ }),
    );
    const dialog = within(
      await screen.findByRole("dialog", {
        name: `Make ${email} the owner of Acme Inc?`,
      }),
    );
    expect(dialog.getAllByText(new RegExp(email))).toHaveLength(2);
    expect(dialog.getByText("Admin")).toBeDefined();
    expect(dialog.getAllByText("Moves to them")).toHaveLength(3);
    expect(dialog.getByText("Only they can hand it back")).toBeDefined();
    expect(
      dialog.getByText(
        "It happens at once. They aren't asked, and get no email from us. You can send a note next.",
      ),
    ).toBeDefined();

    await userEvent.click(
      dialog.getByRole("button", { name: "Make them the owner" }),
    );
    const card = within(
      await screen.findByRole("region", { name: `${email} owns Acme Inc now` }),
    );
    expect(
      card.getByText(
        "You're an admin. We don't email them about this, so send a note. It says what is now theirs, and asks to keep you on the credits.",
      ),
    ).toBeDefined();
    expect(
      mailOf(card.getByRole("link", { name: "Send them a note" })).body,
    ).toMatch(/^Hi,\n/);
  });

  it("greets nobody by an address that stands for their name", async () => {
    const { email } = ADMIN_MEMBER;
    serveOrg([OWNER_MEMBER, { ...ADMIN_MEMBER, name: email }]);
    render(<OrganizationSettingsPage />);
    const panel = await open(email);
    await userEvent.click(panel.getByRole("button", { name: /the owner/ }));
    const dialog = within(await screen.findByRole("dialog"));
    await userEvent.click(
      dialog.getByRole("button", { name: /^Make .* the owner$/ }),
    );

    const note = await screen.findByRole("link", { name: /a note$/ });
    expect(mailOf(note).body).toMatch(/^Hi,\n/);
  });

  it("can't be left while it happens, and can be tried again", async () => {
    let isDown = true;
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    serveOrg([OWNER_MEMBER, ADMIN_MEMBER]);
    server.use(
      http.post("*/api/orgs/:orgId/transfer-ownership", async () => {
        if (!isDown) return;
        await held;
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    render(<OrganizationSettingsPage />);
    const dialog = await openHandover();
    try {
      await userEvent.click(
        dialog.getByRole("button", { name: "Make Adam the owner" }),
      );
      await userEvent.keyboard("{Escape}");
      const stillOpen = within(
        screen.getByRole("dialog", {
          name: "Make Adam the owner of Acme Inc?",
        }),
      );
      expect(
        stillOpen.getByRole("button", { name: "Stay the owner" }),
      ).toHaveProperty("disabled", true);
    } finally {
      answer();
    }

    expect((await dialog.findByRole("alert")).textContent).toBe(
      "We couldn't hand Acme Inc over. Nothing has changed.",
    );
    isDown = false;
    await userEvent.click(dialog.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("region", { name: "Adam owns Acme Inc now" }),
    ).toBeDefined();
  });

  // The server hands it over, but its answer doesn't arrive.
  function loseTheAnswer(canReadMembers: () => boolean) {
    let isHandedOver = false;
    server.use(
      http.post("*/api/orgs/:orgId/transfer-ownership", () => {
        isHandedOver = true;
        return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
      }),
      http.get("*/api/orgs/:orgId/members", () =>
        isHandedOver && !canReadMembers()
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json(
              [OWNER_MEMBER, ADMIN_MEMBER].map((member) => ({
                ...member,
                is_owner:
                  member === (isHandedOver ? ADMIN_MEMBER : OWNER_MEMBER),
              })),
            ),
      ),
    );
  }

  it("is finished when only the answer got lost", async () => {
    serveOrg([OWNER_MEMBER, ADMIN_MEMBER]);
    loseTheAnswer(() => true);
    render(<OrganizationSettingsPage />);
    const dialog = await openHandover();
    await userEvent.click(
      dialog.getByRole("button", { name: "Make Adam the owner" }),
    );
    expect(
      await screen.findByRole("region", { name: "Adam owns Acme Inc now" }),
    ).toBeDefined();
  });

  it("says when it isn't known, and checks again", async () => {
    let canRead = false;
    serveOrg([OWNER_MEMBER, ADMIN_MEMBER]);
    loseTheAnswer(() => canRead);
    render(<OrganizationSettingsPage />);
    const dialog = await openHandover();
    await userEvent.click(
      dialog.getByRole("button", { name: "Make Adam the owner" }),
    );
    expect((await dialog.findByRole("alert")).textContent).toBe(
      "We don't know whether Acme Inc was handed over.",
    );
    expect(dialog.queryByRole("button", { name: "Try again" })).toBeNull();

    canRead = true;
    await userEvent.click(dialog.getByRole("button", { name: "Check again" }));
    expect(
      await screen.findByRole("region", { name: "Adam owns Acme Inc now" }),
    ).toBeDefined();
  });

  it("offers the note also when the members can't be read again", async () => {
    let isHandedOver = false;
    const readAgain = vi.fn();
    serveOrg([OWNER_MEMBER, ADMIN_MEMBER]);
    server.use(
      http.post("*/api/orgs/:orgId/transfer-ownership", () => {
        isHandedOver = true;
        return HttpResponse.json(null);
      }),
      http.get("*/api/orgs/:orgId/members", () => {
        if (!isHandedOver)
          return HttpResponse.json([OWNER_MEMBER, ADMIN_MEMBER]);
        readAgain();
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    render(<OrganizationSettingsPage />);
    const dialog = await openHandover();
    await userEvent.click(
      dialog.getByRole("button", { name: "Make Adam the owner" }),
    );
    const card = within(
      await screen.findByRole("region", { name: "Adam owns Acme Inc now" }),
    );
    expect(readAgain).toHaveBeenCalled();
    expect(card.getByRole("button", { name: "Copy the note" })).toBeDefined();
    const own = await open("Jane");
    expect(own.getByRole("button", { name: /^Leave Acme Inc/ })).toBeDefined();
  });

  it("speaks of no credits while the plan isn't known", async () => {
    serveOrg([OWNER_MEMBER, ADMIN_MEMBER]);
    server.use(
      http.get("*/api/orgs/:orgId/plan", () =>
        HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    render(<OrganizationSettingsPage />);
    const dialog = await openHandover();
    expect(lines(dialog)).toHaveLength(4);
    expect(dialog.queryByText(/credit/)).toBeNull();
  });

  it("isn't offered by an admin", async () => {
    serveOrg(membersViewedAs(ADMIN_MEMBER, [PLAIN_MEMBER]));
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");
    expect(
      panel.getByRole("button", { name: "Remove Bob from Acme Inc" }),
    ).toBeDefined();
    expect(panel.queryByRole("button", { name: /the owner/ })).toBeNull();
  });

  it.each([
    [
      [OWNER_MEMBER, PLAIN_MEMBER],
      "To hand it over, open the person who should take over.",
    ],
    [
      [OWNER_MEMBER],
      "To hand it over, open the person who should take over. Invite someone first.",
    ],
  ])("is explained on the owner's own row", async (members, sentence) => {
    serveOrg(members);
    render(<OrganizationSettingsPage />);
    const panel = await open("Jane");
    expect(panel.getByText(sentence)).toBeDefined();
    expect(panel.queryByText(/^Leave/)).toBeNull();
  });
});

describe("Coming back as the owner", () => {
  const asAdmin = [
    { ...ADMIN_MEMBER, user_id: "someone-else", is_owner: true },
    { ...OWNER_MEMBER, is_owner: false },
  ];
  const asOwner = [{ ...ADMIN_MEMBER, user_id: "someone-else" }, OWNER_MEMBER];

  async function visit(
    members: OrgMemberResponse[],
    options: Parameters<typeof mockOrg>[0] = {},
  ) {
    const served = serveOrg(members, options);
    const page = render(<OrganizationSettingsPage />);
    await screen.findByText(
      members.length === 1 ? "1 member" : `${members.length} members`,
    );
    return { ...served, leave: page.unmount };
  }

  const card = () =>
    screen.queryByRole("region", { name: "You own Acme Inc now" });

  it("says so once, with what is theirs now", async () => {
    (await visit(asAdmin)).leave();
    const { roles, leave } = await visit(asOwner);

    const shown = within(card()!);
    expect(
      shown.getByText(
        "Adam owned it when you were last here, and is an admin now.",
      ),
    ).toBeDefined();
    await shown.findByText("$2,174.40 left");
    expect(lines(shown)).toEqual([
      "Only you can change roles or remove an admin",
      "You can see Acme Inc's credits$2,174.40 leftBilling",
      "Only you can hand Acme Inc over, or back to Adam",
      "Adam can't see the credits any moreMake Adam a billing manager too",
    ]);
    expect(
      shown.getByRole("link", { name: "Billing" }).getAttribute("href"),
    ).toBe("/settings/billing");

    await userEvent.click(
      shown.getByRole("button", { name: "Make Adam a billing manager too" }),
    );
    expect(
      await shown.findByText("Adam is a billing manager too"),
    ).toBeDefined();
    expect(roles).toEqual([{ is_admin: true, is_billing_manager: true }]);

    await userEvent.click(shown.getByRole("button", { name: "Got it" }));
    expect(card()).toBeNull();
    leave();
    await visit(asOwner);
    expect(card()).toBeNull();
  });

  it("says less when the last owner has left, or payments are off", async () => {
    (await visit(asAdmin)).leave();
    await visit([OWNER_MEMBER], { plan: PAYMENTS_OFF });
    const shown = within(card()!);
    expect(
      shown.getByText("Somebody else owned it when you were last here."),
    ).toBeDefined();
    expect(lines(shown)).toEqual([
      "Only you can change roles or remove an admin",
      "Only you can hand Acme Inc over",
    ]);
  });

  it("is remembered for each organization and each person", async () => {
    const adam = { ...ADMIN_MEMBER, user_id: "adam" };
    const janes = [OWNER_MEMBER, adam];
    const adams = [
      { ...OWNER_MEMBER, is_owner: false },
      { ...adam, is_owner: true },
    ];
    const as = (
      orgId: string,
      members: OrgMemberResponse[],
      currentMember: OrgMemberResponse | null,
    ) => ({ orgId, members, currentMember });
    const { result, rerender } = renderHook(useLastSeenOwner, {
      initialProps: as("org-a", janes, null),
    });
    rerender(as("org-a", janes, adam));
    expect(result.current.isNewOwner).toBe(false);
    rerender(as("org-b", adams, adams[1]));
    expect(result.current.isNewOwner).toBe(false);
    rerender(as("org-a", adams, adams[1]));
    expect(result.current.isNewOwner).toBe(true);
    expect(result.current.previousOwner?.name).toBe(OWNER_MEMBER.name);
  });

  it("says nothing to somebody who has owned it all along", async () => {
    (await visit(asOwner)).leave();
    await visit(asOwner);
    expect(card()).toBeNull();
  });
});

describe("Leaving", () => {
  it("tells a member who can remove them, what is deleted, and writes to the owner", async () => {
    serveOrg(
      membersViewedAs(PLAIN_MEMBER, [ADMIN_MEMBER, ADMIN_BILLING_MEMBER]),
    );
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");
    expect(
      panel.getByText(
        "You can't leave by yourself yet. See who can remove you, and what is deleted.",
      ),
    ).toBeDefined();
    await userEvent.click(
      panel.getByRole("button", { name: /^Leave Acme Inc/ }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Leaving Acme Inc" }),
    );

    expect(
      dialog.getByText(
        "You can't leave by yourself yet. Olivia or an admin (Abby or Adam) can remove you. When that happens:",
      ),
    ).toBeDefined();
    expect(lines(dialog)).toEqual([
      "Your chats, files and experts in Acme IncWith what Otto remembers of you there.Deleted",
      "Your runs, schedules, triggers and templatesDeleted",
      "Your own connections and API keys in Acme IncAnything built on the keys stops working.Deleted",
      "Workflows only you can openTheir Marketplace listings go too.Deleted",
      "Workflows other people useThey go to the owner or a teammateStay at Acme Inc",
      "Your personal account, and everything in itStay yours",
    ]);
    expect(
      dialog.getByText(
        "The button opens an email to Olivia. Nothing is removed until Olivia does it.",
      ),
    ).toBeDefined();
    expect(
      mailOf(dialog.getByRole("link", { name: "Ask Olivia to remove you" })),
    ).toEqual({
      to: "jane@acme.test",
      subject: "Please remove me from Acme Inc",
      body: "Hi Olivia, please remove me from Acme Inc on AutoGPT. I know my chats, files, runs and experts there will be deleted.\n\nThanks, Bob",
    });

    await userEvent.click(
      dialog.getByRole("button", { name: "Stay at Acme Inc" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("speaks of an owner without a name by their role, and greets nobody by address", async () => {
    const [owner, ...others] = membersViewedAs(PLAIN_MEMBER);
    serveOrg([{ ...owner, name: null }, ...others]);
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");
    await userEvent.click(
      panel.getByRole("button", { name: /^Leave Acme Inc/ }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Leaving Acme Inc" }),
    );

    expect(
      dialog.getByText(
        "You can't leave by yourself yet. The owner can remove you. When that happens:",
      ),
    ).toBeDefined();
    expect(
      dialog.getByText(
        "The button opens an email to the owner. Nothing is removed until the owner does it.",
      ),
    ).toBeDefined();
    expect(
      mailOf(dialog.getByRole("link", { name: "Ask the owner to remove you" })),
    ).toEqual({
      to: "jane@acme.test",
      subject: "Please remove me from Acme Inc",
      body: "Hi, please remove me from Acme Inc on AutoGPT. I know my chats, files, runs and experts there will be deleted.\n\nThanks, Bob",
    });
  });

  it("leaves a long name out of the button and the mark", async () => {
    const org = { ...TEAM_ORG, name: "Northwind Trading Company" };
    seedActiveOrg(org);
    serveOrg(membersViewedAs(PLAIN_MEMBER), { org });
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");
    await userEvent.click(
      panel.getByRole("button", { name: /^Leave Northwind/ }),
    );
    const dialog = within(
      await screen.findByRole("dialog", {
        name: "Leaving Northwind Trading Company",
      }),
    );
    expect(dialog.getByRole("button", { name: "Stay" })).toBeDefined();
    expect(lines(dialog)).toContain(
      "Workflows other people useThey go to the owner or a teammateStay there",
    );
  });

  it.each([
    [[], "Olivia can remove you."],
    [
      ["1", "2", "3", "4"].map((id) => ({ ...ADMIN_MEMBER, user_id: id })),
      "Olivia or an admin can remove you.",
    ],
    [[{ ...ADMIN_MEMBER, name: null }], "Olivia or an admin can remove you."],
    [
      [{ ...ADMIN_MEMBER, name: null }, ADMIN_BILLING_MEMBER],
      "Olivia or an admin (Abby) can remove you.",
    ],
  ])("doesn't list no admins, or many", async (admins, sentence) => {
    serveOrg(membersViewedAs(PLAIN_MEMBER, admins));
    render(<OrganizationSettingsPage />);
    const dialog = await openLeave("Bob");
    expect(
      dialog.getByText(
        `You can't leave by yourself yet. ${sentence} When that happens:`,
      ),
    ).toBeDefined();
  });

  it.each([
    ["Adam", ADMIN_MEMBER, "user-owner"],
    ["Adam", ADMIN_MEMBER, "someone-else"],
    ["Billy", BILLING_MEMBER, "someone-else"],
  ])(
    "sends %s, who has a role, to the owner (%#)",
    async (name, viewer, sender) => {
      serveOrg(membersViewedAs(viewer), {
        orgInvitations: [
          {
            id: "invite-mei",
            email: "mei@acme.test",
            is_admin: false,
            is_billing_manager: false,
            team_ids: [],
            created_at: new Date(),
            expires_at: new Date(Date.now() + 86_400_000),
            invited_by_user_id: sender,
          },
        ],
      });
      render(<OrganizationSettingsPage />);
      const panel = await open(name);
      expect(
        panel.getByText("Only Olivia can remove you, because you have a role."),
      ).toBeDefined();
      await userEvent.click(
        panel.getByRole("button", { name: /^Leave Acme Inc/ }),
      );
      const dialog = within(
        await screen.findByRole("dialog", { name: "Leaving Acme Inc" }),
      );
      expect(
        dialog.getByText(
          "You can't leave by yourself yet. Only Olivia can remove you, because you have a role. When that happens:",
        ),
      ).toBeDefined();
      await waitFor(() =>
        expect(
          lines(dialog).filter((line) => /invitations/i.test(line ?? "")),
        ).toEqual(
          sender === "user-owner"
            ? ["Invitations you sent that nobody has acceptedTaken backDeleted"]
            : [],
        ),
      );
    },
  );

  it.each([
    ["Adam", ADMIN_MEMBER, true],
    ["Billy", BILLING_MEMBER, false],
  ])(
    "mentions invitations that can't be read only to a role that sends them: %s",
    async (name, viewer, isMentioned) => {
      serveOrg(membersViewedAs(viewer));
      server.use(
        http.get("*/api/orgs/:orgId/invitations", () =>
          HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
      );
      render(<OrganizationSettingsPage />);
      await screen.findByText("Couldn't load invitations.");
      const dialog = await openLeave(name);
      expect(
        dialog.queryByText(
          "Any invitations you sent that nobody has accepted",
        ) !== null,
      ).toBe(isMentioned);
    },
  );
});
