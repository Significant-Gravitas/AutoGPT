import { focusManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { planOf } from "@/tests/integrations/org-plan";

import {
  ASK_ABOUT_PLAN_URL,
  ASK_FOR_SEATS_URL,
  ASK_TO_DELETE_URL,
} from "../../organization/components/MembersSection/plan";
import {
  addressChanged,
  asReadBy,
  closeOrgBilling,
  JONAS,
  LAST_DAY_DEC_20,
  LAST_DAY_DEC_31,
  NADIA,
  NICHOLAS,
  openOrgBilling,
  PEOPLE,
  person,
  planForMember,
  PRIYA,
  SAM,
  TODAY,
} from "./org-billing-fixtures";

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
  useBillingStatus: () => ({ isBillingEnabled: true, isResolved: true }),
}));

const toasted = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: toasted,
}));

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(TODAY);
});

afterEach(() => {
  focusManager.setFocused(undefined);
  closeOrgBilling();
  toasted.mockClear();
});

// The email as "Open in my mail" hands it to the mail program.
function sentEmail() {
  const link = screen.getByRole("link", { name: "Open in my mail" });
  const href = link.getAttribute("href") ?? "";
  expect(href).toMatch(/^mailto:/);
  const [to, query] = href.replace("mailto:", "").split("?");
  const fields = new URLSearchParams(query);
  return {
    to,
    subject: fields.get("subject"),
    body: fields.get("body")?.replaceAll("\r\n", "\n"),
  };
}

const ENDED = {
  state: "ended",
  ends_at: LAST_DAY_DEC_20,
  full_access_until: LAST_DAY_DEC_20,
  seats: null,
  seats_in_use: null,
} satisfies Partial<OrgPlanResponse>;

describe("Emailing AutoGPT about an organization's plan", () => {
  it("opens a written request for seats, and sends the number typed into it", async () => {
    openOrgBilling({ viewer: NICHOLAS, plan: planOf() });
    const user = userEvent.setup();

    await user.click(
      await screen.findByRole("button", { name: "Email AutoGPT" }),
    );

    const dialog = within(
      await screen.findByRole("dialog", {
        name: "Email AutoGPT about Acme's plan",
      }),
    );
    expect(dialog.getByRole("radio", { name: "More seats" })).toHaveProperty(
      "checked",
      true,
    );
    expect(sentEmail()).toEqual({
      to: "sales@agpt.co",
      subject: "Acme: 5 more seats on our Team plan",
      body: "Hi, I'm Nicholas, the owner of Acme on AutoGPT.\n\nWe're on the Team plan: 15 seats, 14 taken, last day Jun 30, 2027.\n\nWe'd like 5 more seats, 20 in all.\n\nThanks,\nNicholas",
    });

    expect(dialog.getByText(/^Nothing is bought here\./).textContent).toMatch(
      /This page then shows the new numbers\.$/,
    );

    const seats = dialog.getByRole<HTMLInputElement>("textbox", {
      name: "Seats",
    });
    await user.clear(seats);
    expect(sentEmail().subject).toBe("Acme: more seats on our Team plan");
    expect(sentEmail().body).toContain("\n\nWe'd like more seats.\n\n");
    await expectTypingKept(seats, "2.5");
    expect(sentEmail().body).toContain("We'd like 2.5 more seats.");
    await user.clear(seats);
    await expectTypingKept(seats, "1");
    expect(sentEmail().subject).toBe("Acme: 1 more seat on our Team plan");
    expect(sentEmail().body).toContain("We'd like 1 more seat, 16 in all.");
  });

  it("rewrites the message for each need, and keeps the numbers typed", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      spend: {
        view: "org",
        total_spent: 177_123,
        transaction_count: 9,
        teams: [],
      },
      search: "?email=seats&count=3",
    });
    const user = userEvent.setup();
    await screen.findByRole("dialog");
    expect(sentEmail().body).toContain("We'd like 3 more seats, 18 in all.");

    await user.click(screen.getByRole("radio", { name: "More credits" }));
    expect(sentEmail().subject).toBe("Acme: more credits");
    await waitFor(() =>
      expect(sentEmail().body).toContain(
        "We have $2,174.40 in credits left and use about $59 a day. We'd like $1,000 more.",
      ),
    );
    const credits = screen.getByRole<HTMLInputElement>("textbox", {
      name: "Credits",
    });
    await user.clear(credits);
    await expectTypingKept(credits, "2500");
    expect(sentEmail().body).toContain("We'd like $2,500 more.");

    await user.click(screen.getByRole("radio", { name: "Something else" }));
    expect(sentEmail().subject).toBe("Acme: a question about our Team plan");
    expect(
      screen.getByText("Add your question before you send it."),
    ).toBeDefined();

    await user.click(screen.getByRole("radio", { name: "More time" }));
    expect(
      screen.getByRole("dialog", {
        name: "Email AutoGPT to renew Acme's plan",
      }),
    ).toBeDefined();
    expect(sentEmail().subject).toBe("Acme: renewing our Team plan");
    expect(sentEmail().body).toContain("We'd like to renew it.");

    await user.click(screen.getByRole("radio", { name: "More seats" }));
    expect(sentEmail().body).toContain("We'd like 3 more seats, 18 in all.");
  });

  it("takes the message out of the address when it closes", async () => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      search: "?tab=subscription&email=time&count=2",
    });
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Close" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() =>
      expect(addressChanged.mock.lastCall?.[0].queryString).toBe(
        "?tab=subscription",
      ),
    );
  });

  it.each([
    ["made yesterday", "2026-12-22T09:00:00Z", "$20"],
    ["made tomorrow, by a clock that is behind", "2026-12-24T09:00:00Z", "$40"],
  ])("works out the pace of an organization %s", async (_, madeAt, pace) => {
    openOrgBilling({
      viewer: NICHOLAS,
      plan: planOf(),
      spend: {
        view: "org",
        total_spent: 4_000,
        transaction_count: 2,
        teams: [],
      },
      madeAt: new Date(madeAt),
      search: "?email=credits",
    });
    await screen.findByRole("dialog");

    await waitFor(() =>
      expect(sentEmail().body).toContain(`use about ${pace} a day`),
    );
  });

  it("stops offering credits once the server refuses the balance", async () => {
    openOrgBilling({
      viewer: PRIYA,
      plan: planOf(),
      search: "?email=other",
      handlers: [
        http.get("*/api/credits", () =>
          HttpResponse.json({ detail: "Not allowed" }, { status: 403 }),
        ),
      ],
    });
    await screen.findByRole("dialog");

    await waitFor(() =>
      expect(screen.queryByRole("radio", { name: "More credits" })).toBeNull(),
    );
  });

  it.each([
    ["an unknown message", NICHOLAS, "?email=refund"],
    [
      "credits, for an admin who can't see the balance",
      NADIA,
      "?email=credits",
    ],
  ])("opens nothing for %s", async (_what, viewer, search) => {
    openOrgBilling({ viewer, plan: planOf(), search });

    expect(
      await screen.findByRole("button", { name: "Email AutoGPT" }),
    ).toBeDefined();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("opens nothing for a member, who asks the owner instead", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      search: "?email=seats",
    });

    expect(
      await screen.findByRole("button", { name: "Ask Nicholas" }),
    ).toBeDefined();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  const SENDERS: [string, OrgMemberResponse, string, boolean][] = [
    ["an admin", NADIA, "Hi, I'm Nadia, an admin of Acme on AutoGPT.", false],
    [
      "a billing manager",
      PRIYA,
      "Hi, I'm Priya, a billing manager at Acme on AutoGPT.",
      true,
    ],
    [
      "an admin with billing",
      JONAS,
      "Hi, I'm Jonas, an admin of Acme on AutoGPT.",
      true,
    ],
  ];
  it.each(SENDERS)(
    "signs it as %s, and offers credits only to who sees the balance",
    async (_role, viewer, greeting, seesBalance) => {
      openOrgBilling({ viewer, plan: planOf(), search: "?email=other" });
      await screen.findByRole("dialog");

      expect(sentEmail().body?.split("\n\n")[0]).toBe(greeting);
      expect(
        screen.queryByRole("radio", { name: "More credits" }) !== null,
      ).toBe(seesBalance);
    },
  );

  it("is signed by the person staff act for, not by who is signed in", async () => {
    openOrgBilling({
      viewer: PRIYA,
      plan: planOf(),
      search: "?email=other",
      beforeRender: () =>
        useAuthStore.setState({
          user: { id: NADIA.user_id, email: NADIA.email } as User,
        }),
    });
    await screen.findByRole("dialog");

    expect(sentEmail().body?.split("\n\n")[0]).toBe(
      "Hi, I'm Priya, a billing manager at Acme on AutoGPT.",
    );
    expect(screen.getByRole("radio", { name: "More credits" })).toBeDefined();
  });

  const PLANS: [string, OrgPlanResponse, string, string][] = [
    [
      "ends within two weeks",
      planOf({ ends_at: LAST_DAY_DEC_31 }),
      "Email AutoGPT to renew",
      "We're on the Team plan: 15 seats, 14 taken, last day Thu, Dec 31.",
    ],
    [
      "has more people than seats",
      planOf({ seats: 10 }),
      "Email AutoGPT",
      "We're on the Team plan: 10 seats, 14 in use, last day Jun 30, 2027.",
    ],
    [
      "has no last day",
      planOf({ ends_at: null }),
      "Email AutoGPT",
      "We're on the Team plan: 15 seats, 14 taken.",
    ],
    [
      "has ended",
      planOf(ENDED),
      "Email AutoGPT to renew",
      "Our Team plan ended on Dec 20.",
    ],
  ];
  it.each(PLANS)(
    "says where the plan stands when it %s",
    async (_what, plan, button, facts) => {
      openOrgBilling({ viewer: NICHOLAS, plan });
      await userEvent
        .setup()
        .click(await screen.findByRole("button", { name: button }));

      await screen.findByRole("dialog");
      expect(sentEmail().body).toContain(`\n\n${facts}\n\n`);
    },
  );

  it.each([
    ["none", "Email AutoGPT to set one up", "Acme has no plan yet."],
    [
      "canceled",
      "Email AutoGPT to start a new one",
      "Acme's plan was canceled.",
    ],
  ] as const)(
    "with the plan %s, asks for a new one and offers nothing else",
    async (state, button, why) => {
      openOrgBilling({
        viewer: NICHOLAS,
        plan: planOf({
          state,
          tier: null,
          ends_at: null,
          seats: null,
          seats_in_use: null,
        }),
      });
      await userEvent
        .setup()
        .click(await screen.findByRole("button", { name: button }));

      await screen.findByRole("dialog");
      expect(screen.queryByRole("radio")).toBeNull();
      expect(sentEmail()).toEqual({
        to: "sales@agpt.co",
        subject: "Acme: setting up a team plan",
        body: `Hi, I'm Nicholas, the owner of Acme on AutoGPT.\n\n${why} We'd like a team plan for 5 people.\n\nThanks,\nNicholas`,
      });
    },
  );

  // The Members page links to `?email=time` whatever became of the plan.
  it.each([
    [
      "ended",
      "Acme: renewing our Team plan",
      "Email AutoGPT to renew Acme's plan",
    ],
    [
      "canceled",
      "Acme: setting up a team plan",
      "Email AutoGPT about Acme's plan",
    ],
    ["none", "Acme: setting up a team plan", "Email AutoGPT about Acme's plan"],
  ] as const)(
    "starts ?email=time on what a plan that is %s needs",
    async (state, subject, title) => {
      openOrgBilling({
        viewer: NICHOLAS,
        plan: planOf({ ...ENDED, state }),
        search: "?email=time",
      });

      await screen.findByRole("dialog", { name: title });
      expect(sentEmail().subject).toBe(subject);
    },
  );

  it.each([
    [ASK_FOR_SEATS_URL, planOf(), "Acme: 5 more seats on our Team plan"],
    [ASK_ABOUT_PLAN_URL, planOf(ENDED), "Acme: renewing our Team plan"],
  ])("opens written from the Members page's %s", async (url, plan, subject) => {
    const [page, search] = url.split("?");
    expect(page).toBe("/settings/billing");
    openOrgBilling({ viewer: NICHOLAS, plan, search: `?${search}` });

    await screen.findByRole("dialog");
    expect(sentEmail()).toMatchObject({ to: "sales@agpt.co", subject });
  });

  it.each([
    ["with a plan", planOf()],
    ["without one", planOf({ ...ENDED, state: "none" })],
  ])("writes for the owner who wants it deleted, %s", async (_, plan) => {
    const search = ASK_TO_DELETE_URL.split("?")[1];
    openOrgBilling({ viewer: NICHOLAS, plan, search: `?${search}` });

    const dialog = within(
      await screen.findByRole("dialog", {
        name: "Email AutoGPT to delete Acme",
      }),
    );
    expect(sentEmail()).toEqual({
      to: "sales@agpt.co",
      subject: "Delete Acme on AutoGPT",
      body: "Hi, I own Acme on AutoGPT and would like it deleted, with everything in it.\n\nNicholas",
    });
    expect(
      dialog.getByText(
        "A person at AutoGPT replies by email. Nothing is deleted until they do.",
      ),
    ).toBeDefined();
    // It is no topic among those about the plan.
    expect(dialog.queryByRole("radio")).toBeNull();
  });

  it("writes about deleting for nobody but the owner", async () => {
    openOrgBilling({ viewer: PRIYA, plan: planOf(), search: "?email=delete" });
    await screen.findByRole("button", { name: "Email AutoGPT" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("copies the message, and says so when it can't", async () => {
    openOrgBilling({ viewer: NICHOLAS, plan: planOf(), search: "?email=time" });
    const user = userEvent.setup();
    const copy = await screen.findByRole("button", {
      name: "Copy the message",
    });

    await user.click(copy);
    expect(await navigator.clipboard.readText()).toBe(sentEmail().body);
    expect(toasted).toHaveBeenLastCalledWith({
      title: "Copied. Send it to sales@agpt.co.",
      variant: "success",
    });

    vi.spyOn(navigator.clipboard, "writeText").mockRejectedValueOnce(
      new Error("blocked"),
    );
    await user.click(copy);
    await waitFor(() =>
      expect(toasted).toHaveBeenLastCalledWith(
        expect.objectContaining({ variant: "destructive" }),
      ),
    );
  });
});

describe("Asking the owner about the plan", () => {
  it("once it has ended, asks the owner, or another who can, to renew it", async () => {
    openOrgBilling({ viewer: SAM, plan: planForMember(ENDED) });
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Ask Nicholas to renew" }),
    );

    await screen.findByRole("dialog", { name: "Ask Nicholas to renew" });
    expect(
      screen.getByRole("radio", { name: "Nicholas, owner" }),
    ).toHaveProperty("checked", true);
    expect(sentEmail()).toEqual({
      to: "nicholas@acme.com",
      subject: "Acme's plan on AutoGPT ended on Dec 20",
      body: "Hi Nicholas,\n\nAcme's plan on AutoGPT ended on Dec 20, so our workflows and chats are read-only. Could you renew it? The button is in Settings, under Billing.\n\nThanks,\nSam",
    });
    expect(
      screen.getByRole("radio", { name: "Jonas, billing manager" }),
    ).toBeDefined();
    expect(screen.getByRole("radio", { name: "Nadia, admin" })).toBeDefined();
    expect(screen.queryByRole("button", { name: /^and / })).toBeNull();

    await user.click(
      screen.getByRole("radio", { name: "Priya, billing manager" }),
    );
    expect(sentEmail().to).toBe("priya@acme.com");
    expect(sentEmail().body).toMatch(/^Hi Priya,/);
  });

  const MORE_ADMINS = [
    person("Elena Rossi", { is_admin: true }),
    person("Tom Ashby", { is_admin: true }),
    person("Mei Tanaka", { is_admin: true }),
  ];

  async function askAmong(people: OrgMemberResponse[]) {
    openOrgBilling({ viewer: SAM, plan: planForMember(ENDED), people });
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Ask Nicholas to renew" }),
    );
    await screen.findByRole("dialog");
    return user;
  }

  function pills() {
    return screen
      .getAllByRole("radio")
      .map((pill) => pill.closest("label")?.textContent);
  }

  const FIRST_FIVE = [
    "Nicholas, owner",
    "Priya, billing manager",
    "Jonas, billing manager",
    "Nadia, admin",
    "Elena, admin",
  ];

  it("offers five people, and the others in a menu, where one chosen gets a pill", async () => {
    const user = await askAmong([...PEOPLE, ...MORE_ADMINS]);
    expect(pills()).toEqual(FIRST_FIVE);

    await user.click(screen.getByRole("button", { name: "and 2 others" }));
    const menu = within(await screen.findByRole("menu"));
    expect(
      menu.getAllByRole("menuitem").map((item) => item.textContent),
    ).toEqual(["Tom Ashby, admin", "Mei Tanaka, admin"]);
    await user.click(menu.getByRole("menuitem", { name: "Mei Tanaka, admin" }));

    const mei = await screen.findByRole("radio", { name: "Mei, admin" });
    expect(mei).toHaveProperty("checked", true);
    await waitFor(() => expect(document.activeElement).toBe(mei));
    expect(pills()).toEqual([...FIRST_FIVE, "Mei, admin"]);
    expect(sentEmail().to).toBe("mei@acme.com");
    expect(
      screen.getByRole("dialog", { name: "Ask Mei to renew" }),
    ).toBeDefined();

    // Her pill stays when another is chosen, until the menu puts one there.
    await user.click(screen.getByRole("radio", { name: "Nicholas, owner" }));
    expect(pills()).toEqual([...FIRST_FIVE, "Mei, admin"]);
    await user.click(screen.getByRole("button", { name: "and 1 other" }));
    await user.click(
      await screen.findByRole("menuitem", { name: "Tom Ashby, admin" }),
    );
    expect(pills()).toEqual([...FIRST_FIVE, "Tom, admin"]);
    expect(screen.getByRole("button", { name: "and 1 other" })).toBeDefined();
  });

  it("tells people of the same name apart, among everybody who can be chosen", async () => {
    const admin = (id: string, name: string) =>
      person(id, { is_admin: true, name });
    const user = await askAmong([
      NICHOLAS,
      admin("Priya", "Priya Shah"),
      admin("Elena", "Elena Rossi"),
      admin("Elena2", "Elena Marsh"),
      admin("Tom", "Tom Ashby"),
      admin("Tom2", "Tom Hale"),
      admin("Elena3", "Elena Rossi"),
      admin("Mei", "Mei Tanaka"),
      admin("Mei2", "Mei Tanaka"),
    ]);
    const firstFive = [
      "Nicholas, owner",
      "Priya, admin",
      "Elena Rossi (elena@acme.com), admin",
      "Elena Marsh, admin",
      "Tom Ashby, admin",
    ];
    expect(pills()).toEqual(firstFive);

    await user.click(screen.getByRole("button", { name: "and 4 others" }));
    const menu = within(await screen.findByRole("menu"));
    expect(
      menu.getAllByRole("menuitem").map((item) => item.textContent),
    ).toEqual([
      "Tom Hale, admin",
      "Elena Rossi (elena3@acme.com), admin",
      "Mei Tanaka (mei@acme.com), admin",
      "Mei Tanaka (mei2@acme.com), admin",
    ]);
    await user.click(
      menu.getByRole("menuitem", { name: "Mei Tanaka (mei2@acme.com), admin" }),
    );
    await waitFor(() =>
      expect(pills()).toEqual([
        ...firstFive,
        "Mei Tanaka (mei2@acme.com), admin",
      ]),
    );
    expect(sentEmail().to).toBe("mei2@acme.com");
  });

  it("keeps the focus in the dialog when the last of the others is chosen", async () => {
    const user = await askAmong([...PEOPLE, ...MORE_ADMINS.slice(0, 2)]);
    screen.getByRole("button", { name: "and 1 other" }).focus();
    await user.keyboard("{Enter}");
    await screen.findByRole("menuitem", { name: "Tom Ashby, admin" });
    await user.keyboard("{Enter}");

    const tom = await screen.findByRole("radio", { name: "Tom, admin" });
    await waitFor(() => expect(document.activeElement).toBe(tom));
    expect(screen.queryByRole("button", { name: /^and / })).toBeNull();
  });

  it("still shows who is chosen once others come before them in the list", async () => {
    const user = await askAmong([...PEOPLE, ...MORE_ADMINS]);
    await user.click(screen.getByRole("radio", { name: "Elena, admin" }));

    // Back in the window the list is read again: Tom manages billing now.
    const people = [...PEOPLE, ...MORE_ADMINS].map((member) =>
      member.name === "Tom Ashby"
        ? { ...member, is_admin: false, is_billing_manager: true }
        : member,
    );
    server.use(
      getGetV2ListOrganizationMembersMockHandler(asReadBy(SAM, people)),
    );
    act(() => {
      focusManager.setFocused(false);
      focusManager.setFocused(true);
    });

    await screen.findByRole("radio", { name: "Tom, billing manager" });
    expect(pills()).toEqual([
      "Nicholas, owner",
      "Priya, billing manager",
      "Jonas, billing manager",
      "Tom, billing manager",
      "Nadia, admin",
      "Elena, admin",
    ]);
    expect(screen.getByRole("radio", { name: "Elena, admin" })).toHaveProperty(
      "checked",
      true,
    );
    expect(sentEmail().to).toBe("elena@acme.com");
  });

  it("leaves the choice as it was when the menu closes without one", async () => {
    const user = await askAmong([...PEOPLE, ...MORE_ADMINS]);
    const others = screen.getByRole("button", { name: "and 2 others" });
    await user.click(others);
    await screen.findByRole("menu");
    await user.keyboard("{Escape}");

    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(others));
    expect(pills()).toEqual(FIRST_FIVE);
    expect(sentEmail().to).toBe("nicholas@acme.com");
  });

  it("is asked for by role where only their address is known", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember({ ...ENDED, owner_name: NICHOLAS.email }),
      people: [
        { ...NICHOLAS, name: null },
        { ...PRIYA, name: PRIYA.email },
        { ...NADIA, name: null },
        SAM,
      ],
    });
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Ask the owner to renew" }),
    );

    await screen.findByRole("dialog", { name: "Ask the owner to renew" });
    expect(sentEmail().to).toBe("nicholas@acme.com");
    expect(
      screen.getByRole("radio", { name: "nicholas@acme.com, owner" }),
    ).toBeDefined();

    expect(sentEmail().body).toMatch(/^Hi,\n/);

    await user.click(
      screen.getByRole("radio", { name: "priya@acme.com, billing manager" }),
    );
    expect(sentEmail().body).toMatch(/^Hi,\n/);
    expect(
      await screen.findByRole("dialog", {
        name: "Ask the billing manager to renew",
      }),
    ).toBeDefined();

    await user.click(
      screen.getByRole("radio", { name: "nadia@acme.com, admin" }),
    );
    expect(sentEmail().to).toBe("nadia@acme.com");
    expect(
      await screen.findByRole("dialog", { name: "Ask the admin to renew" }),
    ).toBeDefined();
  });

  it("is asked for by role when only the plan names their address", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember({ owner_name: NICHOLAS.email }),
      handlers: [
        http.get("*/api/orgs/:orgId/members", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    expect(
      await screen.findByRole("button", { name: "Ask the owner" }),
    ).toBeDefined();
  });

  it("doesn't call anything read-only in the grace days", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember({ ...ENDED, state: "grace" }),
    });
    await userEvent
      .setup()
      .click(
        await screen.findByRole("button", { name: "Ask Nicholas to renew" }),
      );

    await screen.findByRole("dialog");
    expect(sentEmail().body).toContain(
      "Acme's plan on AutoGPT ended on Dec 20. Could you renew it?",
    );
  });

  it("while it runs, leaves room for a question", async () => {
    openOrgBilling({ viewer: SAM, plan: planForMember() });
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Ask Nicholas" }));

    await screen.findByRole("dialog", {
      name: "Ask Nicholas about Acme's plan",
    });
    expect(sentEmail()).toEqual({
      to: "nicholas@acme.com",
      subject: "A question about Acme's plan on AutoGPT",
      body: "Hi Nicholas,\n\n\n\nThanks,\nSam",
    });
    expect(
      screen.getByText("Add your question before you send it."),
    ).toBeDefined();
  });

  it.each(["none", "canceled"] as const)(
    "with the plan %s, asks the owner alone to get one",
    async (state) => {
      openOrgBilling({ viewer: SAM, plan: planForMember({ state }) });
      await userEvent
        .setup()
        .click(await screen.findByRole("button", { name: "Ask Nicholas" }));

      await screen.findByRole("dialog");
      expect(screen.queryByRole("radio")).toBeNull();
      expect(sentEmail()).toEqual({
        to: "nicholas@acme.com",
        subject: "Acme has no plan on AutoGPT right now",
        body: "Hi Nicholas,\n\nAcme has no plan on AutoGPT right now, so chats and workflows can't start. Could you ask AutoGPT for one? The button is in Settings, under Billing.\n\nThanks,\nSam",
      });
    },
  );

  it("reads whom to ask again when it couldn't be read", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      handlers: [
        http.get("*/api/orgs/:orgId/members", () =>
          HttpResponse.json({ detail: "down" }, { status: 503 }),
        ),
      ],
    });
    const user = userEvent.setup();
    const ask = await screen.findByRole("button", { name: "Ask Nicholas" });

    await user.click(ask);
    await waitFor(() =>
      expect(toasted).toHaveBeenLastCalledWith(
        expect.objectContaining({ title: "Couldn't load whom to ask" }),
      ),
    );
    expect(screen.queryByRole("dialog")).toBeNull();

    server.use(getGetV2ListOrganizationMembersMockHandler(asReadBy(SAM)));
    await user.click(ask);
    await screen.findByRole("dialog");
    expect(sentEmail().to).toBe("nicholas@acme.com");
  });

  it("offers no button when nobody it could ask has an email address", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember(),
      people: PEOPLE.map((member) => ({ ...member, email: "" })),
    });

    expect(
      await screen.findByRole("region", { name: "Your allowance" }),
    ).toBeDefined();
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /^Ask/ })).toBeNull(),
    );
  });

  it("offers nobody to write to where no plan is needed", async () => {
    openOrgBilling({
      viewer: SAM,
      plan: planForMember({ state: "not_required", tier: null }),
    });

    expect(await screen.findByText("No plan needed")).toBeDefined();
    expect(screen.queryByRole("button", { name: /^(Ask|Email)/ })).toBeNull();
  });
});
