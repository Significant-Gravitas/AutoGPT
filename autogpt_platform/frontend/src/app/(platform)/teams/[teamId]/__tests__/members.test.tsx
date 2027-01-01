import { QueryClient, focusManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL } from "../../__tests__/fixtures";
import { renderPage } from "../../__tests__/render-page";
import TeamPlacePage from "../page";
import {
  DESIGN_MEMBERS,
  ELENA,
  GRACE,
  LEE,
  NADIA,
  NICHOLAS,
  PRIYA,
  orgMember,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
} from "./place";

const MEMBERS_PATH = "/api/proxy/api/orgs/:orgId/workspaces/:wsId/members";

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useParams: () => ({ teamId: "team-design" }),
    useRouter: () => ({
      push: vi.fn(),
      replace: vi.fn(),
      prefetch: vi.fn(),
    }),
    usePathname: () => "/teams/team-design",
    useSearchParams: () => new URLSearchParams(),
  };
});

type Place = NonNullable<Parameters<typeof serveTeam>[0]>;

let sent: string[];
let members: TeamMemberResponse[];

/** Design's Members tab. The server keeps what the page changes. */
async function openMembers(place: Place = {}, queryClient?: QueryClient) {
  members = place.members ?? DESIGN_MEMBERS;
  serveTeam(place);
  server.use(
    http.get(MEMBERS_PATH, () => HttpResponse.json(members)),
    http.post(MEMBERS_PATH, async ({ request }) => {
      const { user_id } = (await request.json()) as { user_id: string };
      sent.push(`add ${user_id}`);
      const person = [ELENA, PRIYA].find((each) => each.id === user_id)!;
      members = [...members, teamMember(person)];
      return HttpResponse.json(teamMember(person));
    }),
    http.patch(`${MEMBERS_PATH}/:uid`, async ({ request, params }) => {
      const { is_admin } = (await request.json()) as { is_admin: boolean };
      sent.push(`${params.uid} admin ${is_admin}`);
      members = members.map((each) =>
        each.user_id === params.uid ? { ...each, is_admin } : each,
      );
      return HttpResponse.json(teamMember(LEE, { is_admin }));
    }),
    http.delete(`${MEMBERS_PATH}/:uid`, ({ params }) => {
      sent.push(`remove ${params.uid}`);
      members = members.filter((each) => each.user_id !== params.uid);
      return new HttpResponse(null, { status: 204 });
    }),
  );
  render(
    <NuqsTestingAdapter searchParams="?tab=members" hasMemory>
      <TeamPlacePage />
      <Toaster />
    </NuqsTestingAdapter>,
    { queryClient },
  );
}

async function rows() {
  return (await screen.findAllByTestId("team-member-row")).map(
    (row) => row.textContent,
  );
}

async function openPerson(name: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: new RegExp(`^${name}`) }),
  );
  return within(await screen.findByRole("dialog", { name }));
}

function isOff(button: HTMLElement) {
  return (button as HTMLButtonElement).disabled;
}

beforeEach(() => {
  vi.useFakeTimers({
    now: new Date("2026-12-23T15:00:00Z"),
    toFake: ["Date"],
  });
  sent = [];
  signInAs(NICHOLAS);
});

afterEach(() => {
  vi.useRealTimers();
  signOut();
});

describe("The members of a team", () => {
  it("lists you first, then the team admins, then by name", async () => {
    await openMembers();

    expect(await rows()).toEqual([
      "NNicholas (you)Member · in Design since Mar 4",
      "NRNadia RahmanTeam admin · since Mar 3",
      "GKGrace KimSince Jul 7",
      "LCLee ChenSince Jun 18",
    ]);
    expect(screen.getByText("4 members of Design")).toBeDefined();
  });

  it("marks the organization's owner, and the year once it is another", async () => {
    signInAs(NADIA);
    await openMembers({
      team: { ...DESIGN, is_team_admin: true },
      members: [
        teamMember(NADIA, { is_admin: true }),
        teamMember(NICHOLAS, { joined_at: new Date("2025-03-03T00:00:00Z") }),
      ],
    });

    expect(await rows()).toEqual([
      "NRNadia Rahman (you)Team admin · in Design since Jun 18",
      "NNicholasSince Mar 3, 2025 · owner of Acme",
    ]);
  });

  it.each([
    ["a member", GRACE],
    ["a billing manager", PRIYA],
  ])("only shows the people to %s, and whom to ask", async (_who, person) => {
    signInAs(person);
    await openMembers();

    expect(
      await screen.findByText("To add someone or change the team, ask Nadia."),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Add people" })).toBeNull();
    expect(screen.queryByRole("button", { name: /^Lee Chen/ })).toBeNull();
  });

  it("names two team admins to ask, and no one when there are more", async () => {
    signInAs(GRACE);
    const admins = [NADIA, LEE, ELENA].map((person) =>
      teamMember(person, { is_admin: true }),
    );
    await openMembers({ members: [...admins.slice(0, 2), teamMember(GRACE)] });
    expect(
      await screen.findByText(
        "To add someone or change the team, ask Lee or Nadia.",
      ),
    ).toBeDefined();

    members = [...admins, teamMember(GRACE)];
    await userEvent.click(screen.getByRole("tab", { name: "Chats" }));
    await userEvent.click(screen.getByRole("tab", { name: "Members" }));
    expect(
      await screen.findByText(
        "To add someone or change the team, ask a team admin.",
      ),
    ).toBeDefined();

    members = [teamMember(GRACE)];
    await userEvent.click(screen.getByRole("tab", { name: "Chats" }));
    await userEvent.click(screen.getByRole("tab", { name: "Members" }));
    expect(
      await screen.findByText(
        "To add someone or change the team, ask Acme's owner or an admin.",
      ),
    ).toBeDefined();
  });

  it("tells the owner who is invited into this team", async () => {
    const invitation = {
      id: "i1",
      email: "mei@acme.test",
      is_admin: false,
      is_billing_manager: false,
      created_at: new Date("2026-12-21T00:00:00Z"),
      expires_at: new Date("2026-12-28T12:00:00Z"),
      team_ids: [DESIGN.id],
    };
    await openMembers({
      invitations: [
        invitation,
        { ...invitation, id: "i2", email: "else@acme.test", team_ids: [] },
        {
          ...invitation,
          id: "i3",
          email: "late@acme.test",
          expires_at: new Date("2026-12-23T14:00:00Z"),
        },
      ],
    });

    expect(
      await screen.findByText(
        "mei@acme.test is invited, with 5 days left. They join Design when they accept.",
      ),
    ).toBeDefined();
    expect(screen.queryByText(/else@acme.test/)).toBeNull();
    expect(screen.queryByText(/late@acme.test/)).toBeNull();
  });

  it("searches more than ten members, and shows twenty at first", async () => {
    await openMembers({
      members: Array.from({ length: 24 }, (_, index) =>
        teamMember({
          id: `p${index}`,
          name: `Person ${String.fromCharCode(65 + index)}`,
          email: `p${index}@acme.test`,
        }),
      ),
    });

    const search = await screen.findByRole("searchbox", {
      name: "Search 24 members",
    });
    expect(await rows()).toHaveLength(20);
    await userEvent.type(search, "person w");
    expect(await rows()).toHaveLength(1);
    await userEvent.type(search, "zz");
    expect(
      screen.getByText("Nobody in Design matches “person wzz”."),
    ).toBeDefined();

    await userEvent.clear(search);
    await userEvent.click(screen.getByRole("button", { name: "Show all 24" }));
    expect(await rows()).toHaveLength(24);
  });

  it.each([
    ["the moment it is sent", "2026-12-23T15:00:30Z", ", with 7 days left"],
    ["a minute before midnight", "2026-12-23T23:59:00Z", ", with 7 days left"],
    ["a minute after midnight", "2026-12-24T00:01:00Z", ", with 6 days left"],
    ["on its last day", "2026-12-29T23:59:00Z", ", with 1 day left"],
    ["after its last day", "2026-12-30T00:01:00Z", " until Wed, 3:00 PM"],
  ])("says how long an invitation is open %s", async (_when, now, open) => {
    vi.setSystemTime(new Date(now));
    await openMembers({
      invitations: [
        {
          id: "i1",
          email: "mei@acme.test",
          is_admin: false,
          is_billing_manager: false,
          created_at: new Date("2026-12-23T15:00:30Z"),
          expires_at: new Date("2026-12-30T15:00:30Z"),
          team_ids: [DESIGN.id],
        },
      ],
    });

    expect(
      await screen.findByText(
        `mei@acme.test is invited${open}. They join Design when they accept.`,
      ),
    ).toBeDefined();
  });

  it("keeps the search somebody is using when ten members are left", async () => {
    const people = Array.from({ length: 11 }, (_, index) =>
      teamMember({
        id: `p${index}`,
        name: `Person ${String.fromCharCode(65 + index)}`,
        email: `p${index}@acme.test`,
      }),
    );
    await openMembers({ members: people });
    await userEvent.type(await screen.findByRole("searchbox"), "person c");

    const panel = await openPerson("Person C");
    await userEvent.click(panel.getByRole("button", { name: /^Remove/ }));
    await userEvent.click(
      await screen.findByRole("button", { name: "Remove Person" }),
    );

    const search = await screen.findByRole("searchbox", {
      name: "Search 10 members",
    });
    await userEvent.clear(search);
    expect(await rows()).toHaveLength(10);
  });

  it("shows General's members by what they do at the organization", async () => {
    await openMembers({ team: { ...GENERAL, id: DESIGN.id } as TeamResponse });

    expect(await rows()).toEqual([
      "NNicholas (you)Owner",
      "EPElena PetrovaAdmin",
      "PSPriya ShahBilling manager",
      "GKGrace KimMember",
      "LCLee ChenMember",
    ]);
    const all = screen.getByRole("link", { name: "All 6, in Acme's members" });
    expect(all.getAttribute("href")).toBe("/settings/organization?tab=members");
    expect(screen.queryByRole("button", { name: "Add people" })).toBeNull();
    expect(screen.queryByRole("button", { name: /^Lee Chen/ })).toBeNull();
  });
});

describe("Adding people", () => {
  async function openAddPeople() {
    await userEvent.click(
      await screen.findByRole("button", { name: "Add people" }),
    );
    return within(await screen.findByRole("dialog"));
  }

  it("adds everyone ticked, from those not in the team yet", async () => {
    await openMembers();
    const dialog = await openAddPeople();

    const boxes = await dialog.findAllByRole("checkbox");
    expect(boxes.map((box) => box.getAttribute("aria-label"))).toEqual([
      "Elena Petrova",
      "Priya Shah",
    ]);
    expect(isOff(dialog.getByRole("button", { name: "Add people" }))).toBe(
      true,
    );

    await userEvent.click(dialog.getByRole("checkbox", { name: "Priya Shah" }));
    expect(
      dialog
        .getAllByRole("checkbox")
        .map((box) => box.getAttribute("aria-label")),
    ).toEqual(["Priya Shah", "Elena Petrova"]);
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Priya Shah",
    );
    expect(dialog.getByRole("button", { name: "Add 1 person" })).toBeDefined();
    await userEvent.click(
      dialog.getByRole("checkbox", { name: "Elena Petrova" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Add 2 people" }));

    expect(await screen.findByText("Added 2 people")).toBeDefined();
    expect(sent.sort()).toEqual([`add ${ELENA.id}`, `add ${PRIYA.id}`]);
    await waitFor(async () => expect(await rows()).toHaveLength(6));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("keeps whom it couldn't add ticked, and tries them again", async () => {
    await openMembers();
    let isRefusing = true;
    server.use(
      http.post(MEMBERS_PATH, async ({ request }) => {
        const { user_id } = (await request.clone().json()) as {
          user_id: string;
        };
        if (isRefusing && user_id === PRIYA.id) {
          return HttpResponse.json({ detail: "no" }, { status: 500 });
        }
      }),
    );
    const dialog = await openAddPeople();

    for (const name of ["Priya Shah", "Elena Petrova"]) {
      await userEvent.click(await dialog.findByRole("checkbox", { name }));
    }
    await userEvent.click(dialog.getByRole("button", { name: "Add 2 people" }));

    expect(
      await dialog.findByText("Priya couldn't be added. Elena is in."),
    ).toBeDefined();
    expect(dialog.getByText("Couldn't add")).toBeDefined();
    expect(dialog.getAllByRole("checkbox")).toHaveLength(1);

    server.use(
      getGetV2ListOrganizationMembersMockHandler([
        orgMember(PRIYA),
        orgMember({ id: "user-omar", name: "Omar", email: "omar@acme.test" }),
      ]),
    );
    focusManager.setFocused(false);
    focusManager.setFocused(true);
    onTestFinished(() => focusManager.setFocused(undefined));
    await userEvent.click(
      await dialog.findByRole("checkbox", { name: "Omar" }),
    );
    expect(dialog.getByRole("button", { name: "Add 2 people" })).toBeDefined();
    await userEvent.click(dialog.getByRole("checkbox", { name: "Omar" }));

    isRefusing = false;
    await userEvent.click(dialog.getByRole("button", { name: "Try again" }));

    expect(await screen.findByText("Added Priya")).toBeDefined();
  });

  it("keeps whom it couldn't add when reading the team again fails", async () => {
    await openMembers(
      {},
      new QueryClient({ defaultOptions: { queries: { retryDelay: 0 } } }),
    );
    server.use(
      http.post(MEMBERS_PATH, () =>
        HttpResponse.json({ detail: "no" }, { status: 500 }),
      ),
    );
    const dialog = await openAddPeople();
    await userEvent.click(
      await dialog.findByRole("checkbox", { name: "Priya Shah" }),
    );
    let failures = 0;
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () => {
        failures += 1;
        return HttpResponse.json({ detail: "no" }, { status: 500 });
      }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Add 1 person" }));

    expect(await screen.findByText("Priya couldn't be added.")).toBeDefined();
    expect(failures).toBeGreaterThan(0);
    const priya = screen.getByRole("checkbox", { name: "Priya Shah" });
    expect(priya.getAttribute("aria-checked")).toBe("true");
  });

  it("drops from the ticked ones somebody who got in another way", async () => {
    await openMembers();
    const dialog = await openAddPeople();
    await userEvent.click(
      await dialog.findByRole("checkbox", { name: "Priya Shah" }),
    );

    members = [...members, teamMember(PRIYA)];
    onTestFinished(() => focusManager.setFocused(undefined));
    focusManager.setFocused(false);
    focusManager.setFocused(true);

    await waitFor(() =>
      expect(dialog.getAllByRole("checkbox")).toHaveLength(1),
    );
    expect(isOff(dialog.getByRole("button", { name: "Add people" }))).toBe(
      true,
    );
  });

  it("counts someone who got in meanwhile as added", async () => {
    await openMembers();
    server.use(
      http.post(MEMBERS_PATH, () => {
        members = [...members, teamMember(PRIYA)];
        return HttpResponse.json(
          { detail: "already a member" },
          { status: 409 },
        );
      }),
    );
    const dialog = await openAddPeople();

    await userEvent.click(
      await dialog.findByRole("checkbox", { name: "Priya Shah" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Add 1 person" }));

    expect(await screen.findByText("Added Priya")).toBeDefined();
  });

  it("doesn't count someone who is being removed as added", async () => {
    await openMembers();
    // The server refuses them as a member, and lists them as none.
    server.use(
      http.post(MEMBERS_PATH, () =>
        HttpResponse.json({ detail: "already a member" }, { status: 409 }),
      ),
    );
    const dialog = await openAddPeople();

    await userEvent.click(
      await dialog.findByRole("checkbox", { name: "Priya Shah" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Add 1 person" }));

    expect(await dialog.findByText("Priya couldn't be added.")).toBeDefined();
  });

  it("finds a person, or says an invitation comes first", async () => {
    await openMembers();
    const dialog = await openAddPeople();

    const search = await dialog.findByRole("searchbox", {
      name: "Search people at Acme",
    });
    await userEvent.type(search, "elena@");
    expect(dialog.getAllByRole("checkbox")).toHaveLength(1);
    await userEvent.type(search, "x");
    expect(
      dialog.getByText(
        "Nobody at Acme matches “elena@x”. Someone new needs an invitation first.",
      ),
    ).toBeDefined();
  });

  it("says so when everyone is in the team", async () => {
    await openMembers({
      members: [...DESIGN_MEMBERS, teamMember(ELENA), teamMember(PRIYA)],
    });
    const dialog = await openAddPeople();

    expect(
      await dialog.findByText("Everyone at Acme is already in Design."),
    ).toBeDefined();
    expect(dialog.queryByRole("button", { name: "Add people" })).toBeNull();
  });

  it("opens from the first tab too", async () => {
    serveTeam();
    renderPage(<TeamPlacePage />);

    expect(await openAddPeople()).toBeDefined();
    expect(
      await screen.findByRole("heading", { name: "Add people to Design" }),
    ).toBeDefined();
  });
});

describe("One member", () => {
  it("becomes a team admin", async () => {
    await openMembers();
    const panel = await openPerson("Lee Chen");

    expect(panel.getByText("lee@acme.test")).toBeDefined();
    expect(panel.getByText("In Design since Jun 18")).toBeDefined();
    expect(panel.queryByRole("button", { name: /^Make/ })).toBeNull();
    expect(
      panel.getByRole("radio", {
        name: "Team admin",
        description: /Also adds and removes people/,
      }),
    ).toBeDefined();
    await userEvent.click(panel.getByRole("radio", { name: "Team admin" }));
    await userEvent.click(
      panel.getByRole("button", { name: "Make Lee a team admin" }),
    );

    expect(await screen.findByText("Lee is now a team admin")).toBeDefined();
    expect(sent).toEqual([`${LEE.id} admin true`]);
    await waitFor(async () =>
      expect((await rows())[1]).toBe("LCLee ChenTeam admin · since Jun 18"),
    );
  });

  it("keeps the role picked when the window gets narrower", async () => {
    const width = window.innerWidth;
    onTestFinished(() => {
      window.innerWidth = width;
    });
    await openMembers();
    const panel = await openPerson("Lee Chen");
    await userEvent.click(panel.getByRole("radio", { name: "Team admin" }));

    act(() => {
      window.innerWidth = 390;
      window.dispatchEvent(new Event("resize"));
    });

    expect(
      screen.getByRole("button", { name: "Make Lee a team admin" }),
    ).toBeDefined();
  });

  it("gives the focus back to the person's row", async () => {
    await openMembers();
    await openPerson("Lee Chen");

    await userEvent.keyboard("{Escape}");

    await waitFor(() =>
      expect(document.activeElement).toBe(
        screen.getByRole("button", { name: /^Lee Chen/ }),
      ),
    );
  });

  it("stays open until the role is saved", async () => {
    await openMembers();
    const saved = Promise.withResolvers<void>();
    onTestFinished(() => saved.resolve());
    server.use(
      http.patch(`${MEMBERS_PATH}/:uid`, async () => {
        await saved.promise;
      }),
    );
    const panel = await openPerson("Lee Chen");
    await userEvent.click(panel.getByRole("radio", { name: "Team admin" }));
    await userEvent.click(panel.getByRole("button", { name: /^Make/ }));

    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("dialog", { name: "Lee Chen" })).toBeDefined();

    saved.resolve();
    expect(await screen.findByText("Lee is now a team admin")).toBeDefined();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("leaves the newest answer about the teams when an older one comes last", async () => {
    await openMembers();
    const olderAnswer = Promise.withResolvers<void>();
    onTestFinished(() => olderAnswer.resolve());
    let listReads = 0;
    let teamReads = 0;
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () => {
        teamReads += 1;
      }),
      http.get("/api/proxy/api/orgs/:orgId/workspaces", async () => {
        listReads += 1;
        if (listReads > 1) {
          return HttpResponse.json([{ ...DESIGN, name: "Newest" }]);
        }
        await olderAnswer.promise;
        return HttpResponse.json([{ ...DESIGN, name: "Older" }]);
      }),
    );
    function teamNames() {
      return useOrgTeamStore.getState().teams.map((team) => team.name);
    }

    for (const name of ["Lee Chen", "Grace Kim"]) {
      const panel = await openPerson(name);
      await userEvent.click(panel.getByRole("radio", { name: "Team admin" }));
      await userEvent.click(panel.getByRole("button", { name: /^Make/ }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    }
    await waitFor(() => expect(teamNames()).toEqual(["Newest"]));
    await waitFor(() => expect(teamReads).toBe(1));

    olderAnswer.resolve();

    await waitFor(() => expect(teamReads).toBe(2));
    expect(teamNames()).toEqual(["Newest"]);
  });

  it("can't be changed while they are the only team admin", async () => {
    await openMembers();
    const panel = await openPerson("Nadia Rahman");

    expect(
      panel.getByText(
        "Design needs one team admin. Make someone else one first, then you can change Nadia.",
      ),
    ).toBeDefined();
    expect(panel.queryByRole("radio")).toBeNull();
    expect(panel.queryByRole("button", { name: /^Remove/ })).toBeNull();
  });

  it("is removed once what happens to their things is on screen", async () => {
    await openMembers();
    const panel = await openPerson("Lee Chen");
    await userEvent.click(
      panel.getByRole("button", { name: "Remove Lee from Design" }),
    );

    const dialog = within(
      await screen.findByRole("dialog", { name: "Remove Lee from Design?" }),
    );
    expect(
      dialog.getAllByRole("listitem").map((line) => line.textContent),
    ).toEqual([
      "Lee's chats, files and file folders hereDeleted",
      "Lee's runs, schedules, triggers, templates, workflow folders and open approvals hereDeleted",
      "Lee's own experts hereWith their routines, memory and skills.Deleted",
      "Workflows Lee added from the Marketplace hereLee can add them again.Deleted",
      "API keys Lee made for DesignAnything built on them stops working.Deleted",
      "Workflows Lee made in DesignThey stay with the teamKept",
    ]);
    expect(sent).toEqual([]);

    await userEvent.click(dialog.getByRole("button", { name: "Remove Lee" }));

    expect(await screen.findByText("Removed Lee from Design")).toBeDefined();
    expect(sent).toEqual([`remove ${LEE.id}`]);
    await waitFor(async () => expect(await rows()).toHaveLength(3));
  });

  it("stays when removing them fails", async () => {
    await openMembers();
    server.use(
      http.delete(`${MEMBERS_PATH}/:uid`, () =>
        HttpResponse.json({ detail: "Try again in a minute" }, { status: 503 }),
      ),
    );
    const panel = await openPerson("Lee Chen");
    await userEvent.click(
      panel.getByRole("button", { name: "Remove Lee from Design" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Remove Lee" }),
    );

    expect(await screen.findByText("Failed to remove member")).toBeDefined();
    await userEvent.click(screen.getByRole("button", { name: "Keep Lee" }));
    expect(await rows()).toHaveLength(4);
  });
});
