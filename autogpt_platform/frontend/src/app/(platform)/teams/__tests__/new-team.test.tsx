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

import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import {
  ELENA,
  EVERYONE,
  GRACE,
  LEE,
  NADIA,
  NICHOLAS,
  PRIYA,
  orgMember,
  signInAs,
  signOut,
  serveTeam,
  teamMember,
} from "../[teamId]/__tests__/place";
import TeamPlacePage from "../[teamId]/page";
import { useNotAddedStore } from "../notAddedStore";
import AllTeamsPage from "../page";
import { DESIGN, GENERAL } from "./fixtures";

const TEAMS_PATH = "/api/proxy/api/orgs/:orgId/workspaces";
const HIRING = "team-hiring";

const route = vi.hoisted(() => ({ push: vi.fn() }));

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useParams: () => ({ teamId: "team-hiring" }),
    useRouter: () => ({
      push: route.push,
      replace: vi.fn(),
      prefetch: vi.fn(),
    }),
    usePathname: () => "/teams",
    useSearchParams: () => new URLSearchParams(),
  };
});

let sent: unknown[];
let refused: string[];
let hiring: TeamResponse | null;
let members: TeamMemberResponse[];

function serveOrgMembers(people: typeof EVERYONE) {
  server.use(
    http.get("/api/proxy/api/orgs/:orgId/members", () =>
      HttpResponse.json(people.map(orgMember)),
    ),
  );
}

/** Acme, where a team can be made and filled. */
function serveAcme(people = EVERYONE) {
  serveTeam();
  serveOrgMembers(people);
  server.use(
    http.get(TEAMS_PATH, () =>
      HttpResponse.json([GENERAL, DESIGN, ...(hiring ? [hiring] : [])]),
    ),
    http.post(TEAMS_PATH, async ({ request }) => {
      const body = (await request.json()) as Partial<TeamResponse>;
      sent.push(body);
      hiring = {
        ...DESIGN,
        ...body,
        id: HIRING,
        member_count: 1,
        is_team_admin: true,
        created_at: new Date(),
      } as TeamResponse;
      members = [
        teamMember(NICHOLAS, { is_admin: true, joined_at: new Date() }),
      ];
      return HttpResponse.json(hiring);
    }),
    http.get(`${TEAMS_PATH}/:wsId`, () => HttpResponse.json(hiring)),
    http.get(`${TEAMS_PATH}/:wsId/members`, () => HttpResponse.json(members)),
    http.post(`${TEAMS_PATH}/:wsId/members`, async ({ request }) => {
      const { user_id } = (await request.json()) as { user_id: string };
      sent.push(user_id);
      if (refused.includes(user_id)) {
        return HttpResponse.json({ detail: "no" }, { status: 500 });
      }
      const person = EVERYONE.find((each) => each.id === user_id)!;
      members = [...members, teamMember(person, { joined_at: new Date() })];
      return HttpResponse.json(teamMember(person));
    }),
  );
}

async function openNewTeam() {
  render(
    <>
      <AllTeamsPage />
      <Toaster />
    </>,
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "New team" }),
  );
  return within(await screen.findByRole("dialog"));
}

async function goToPeople(
  dialog: Awaited<ReturnType<typeof openNewTeam>>,
  name = "Hiring",
) {
  await userEvent.type(dialog.getByLabelText("Name"), name);
  await userEvent.click(
    dialog.getByRole("button", { name: "Next: who's in it" }),
  );
}

async function tick(
  dialog: Awaited<ReturnType<typeof openNewTeam>>,
  ...names: string[]
) {
  for (const name of names) {
    await userEvent.click(await dialog.findByRole("checkbox", { name }));
  }
}

/** Everything the page asked for has been answered. */
async function settled(queryClient: QueryClient) {
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
}

/** The new team's page, on its members. */
function openMembers() {
  render(
    <NuqsTestingAdapter searchParams="?tab=members" hasMemory>
      <TeamPlacePage />
    </NuqsTestingAdapter>,
  );
}

/** Makes Hiring with Lee, whom the server refuses, and opens its members. */
async function makeTeamWithoutLee() {
  refused = [LEE.id];
  const dialog = await openNewTeam();
  await goToPeople(dialog);
  await tick(dialog, "Lee Chen");
  await userEvent.click(
    dialog.getByRole("button", { name: "Create team with 2 members" }),
  );
  await waitFor(() => expect(route.push).toHaveBeenCalled());
  openMembers();
  expect(await screen.findByText("Lee couldn't be added")).toBeDefined();
}

function readAgain() {
  focusManager.setFocused(false);
  focusManager.setFocused(true);
}

beforeEach(() => {
  useNotAddedStore.setState(useNotAddedStore.getInitialState(), true);
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState(), true);
  sent = [];
  refused = [];
  hiring = null;
  members = [];
  route.push.mockClear();
  signInAs(NICHOLAS);
  serveAcme();
});

afterEach(() => {
  focusManager.setFocused(undefined);
  signOut();
});

describe("New team", () => {
  it.each([
    ["the owner", NICHOLAS, true],
    ["an admin", ELENA, true],
    ["a billing manager", PRIYA, false],
    ["a member who is a team admin", NADIA, false],
    ["a member", GRACE, false],
  ])("is for %s: %s", async (_who, person, isOffered) => {
    signInAs(person);
    const queryClient = new QueryClient();
    render(<AllTeamsPage />, { queryClient });

    await screen.findByRole("region", { name: "Your teams" });
    await settled(queryClient);
    if (isOffered) {
      expect(
        await screen.findByRole("button", { name: "New team" }),
      ).toBeDefined();
    } else {
      expect(screen.queryByRole("button", { name: "New team" })).toBeNull();
    }
  });

  it("opens from a link, and takes the link's mark off the address", async () => {
    const onUrlUpdate = vi.fn();
    render(
      <NuqsTestingAdapter
        searchParams="?new=1"
        hasMemory
        resetUrlUpdateQueueOnMount={false}
        onUrlUpdate={onUrlUpdate}
      >
        <AllTeamsPage />
      </NuqsTestingAdapter>,
    );
    const dialog = within(await screen.findByRole("dialog"));

    expect(dialog.getByRole("heading", { name: "New team" })).toBeDefined();
    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenLastCalledWith(
        expect.objectContaining({ queryString: "" }),
      ),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("doesn't open from the link for someone who can't make a team", async () => {
    signInAs(GRACE);
    const queryClient = new QueryClient();
    render(
      <NuqsTestingAdapter searchParams="?new=1" hasMemory>
        <AllTeamsPage />
      </NuqsTestingAdapter>,
      { queryClient },
    );

    await screen.findByRole("region", { name: "Your teams" });
    await settled(queryClient);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("makes a team, adds who was ticked, and opens its members", async () => {
    const dialog = await openNewTeam();
    const next = dialog.getByRole<HTMLButtonElement>("button", {
      name: "Next: who's in it",
    });
    expect(next.disabled).toBe(true);

    await userEvent.type(
      dialog.getByLabelText("What is it for?"),
      "Interviews and offers",
    );
    await userEvent.click(
      dialog.getByRole("radio", { name: "Only people who are added" }),
    );
    await goToPeople(dialog);

    expect(
      await dialog.findByRole("heading", { name: "Who is in Hiring?" }),
    ).toBeDefined();
    expect(
      dialog.getByText("You're in it too, as its team admin."),
    ).toBeDefined();
    expect(dialog.queryByRole("checkbox", { name: "Nicholas" })).toBeNull();
    await tick(dialog, "Nadia Rahman", "Lee Chen");
    await userEvent.click(
      dialog.getByRole("button", { name: "Create team with 3 members" }),
    );

    expect(await screen.findByText("Hiring is ready")).toBeDefined();
    expect(screen.getByText("Nadia and Lee can open it now.")).toBeDefined();
    expect(sent).toEqual([
      {
        name: "Hiring",
        description: "Interviews and offers",
        join_policy: "PRIVATE",
      },
      NADIA.id,
      LEE.id,
    ]);
    await waitFor(() =>
      expect(route.push).toHaveBeenCalledWith("/teams/team-hiring?tab=members"),
    );
    expect(useOrgTeamStore.getState().teams.map((each) => each.id)).toContain(
      HIRING,
    );
  });

  it("counts more than three people", async () => {
    const dialog = await openNewTeam();
    await goToPeople(dialog);
    await tick(
      dialog,
      "Nadia Rahman",
      "Lee Chen",
      "Grace Kim",
      "Elena Petrova",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Create team with 5 members" }),
    );
    expect(await screen.findByText("4 people can open it now.")).toBeDefined();

    expect(sent).toHaveLength(5);
  });

  it("names nobody for a team of one", async () => {
    const dialog = await openNewTeam();
    await goToPeople(dialog, "Solo");
    await dialog.findByRole("checkbox", { name: "Lee Chen" });
    await userEvent.click(dialog.getByRole("button", { name: "Create team" }));

    expect(await screen.findByText("Solo is ready")).toBeDefined();
    expect(screen.queryByText(/can open it now/)).toBeNull();
    expect(sent).toHaveLength(1);
  });

  it("adds five people at a time", async () => {
    const crowd = Array.from({ length: 7 }, (_, index) => ({
      id: `p${index}`,
      name: `Person ${index}`,
      email: `p${index}@acme.test`,
    }));
    serveAcme([NICHOLAS, ...crowd]);
    const batch = Promise.withResolvers<void>();
    onTestFinished(() => batch.resolve());
    let asked = 0;
    server.use(
      http.post(`${TEAMS_PATH}/:wsId/members`, async () => {
        asked += 1;
        await batch.promise;
        return HttpResponse.json(teamMember(LEE));
      }),
    );
    const dialog = await openNewTeam();
    await goToPeople(dialog);
    await tick(dialog, ...crowd.map((person) => person.name));
    await userEvent.click(
      dialog.getByRole("button", { name: "Create team with 8 members" }),
    );
    await waitFor(() => expect(asked).toBe(5));

    batch.resolve();

    expect(await screen.findByText("7 people can open it now.")).toBeDefined();
    expect(asked).toBe(7);
  });

  it("keeps the people and the ticks when reading them again fails", async () => {
    let failures = 0;
    const dialog = await openNewTeam();
    await goToPeople(dialog);
    await tick(dialog, "Lee Chen");
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/members", () => {
        failures += 1;
        return HttpResponse.json({ detail: "no" }, { status: 500 });
      }),
    );
    readAgain();
    await waitFor(() => expect(failures).toBeGreaterThan(0));

    await userEvent.click(
      dialog.getByRole("button", { name: "Create team with 2 members" }),
    );
    expect(await screen.findByText("Lee can open it now.")).toBeDefined();
  });

  it("drops from the ticked ones somebody who has left the organization", async () => {
    const dialog = await openNewTeam();
    await goToPeople(dialog);
    await tick(dialog, "Grace Kim", "Lee Chen");

    serveAcme(EVERYONE.filter((person) => person !== LEE));
    focusManager.setFocused(false);
    focusManager.setFocused(true);

    await userEvent.click(
      await dialog.findByRole("button", { name: "Create team with 2 members" }),
    );
    expect(await screen.findByText("Grace can open it now.")).toBeDefined();
    expect(sent.slice(1)).toEqual([GRACE.id]);
  });

  it("goes back with everything kept", async () => {
    const dialog = await openNewTeam();
    await expectTypingKept(
      dialog.getByLabelText<HTMLInputElement>("What is it for?"),
      "Offers",
    );
    await goToPeople(dialog);
    await tick(dialog, "Lee Chen");
    await userEvent.click(dialog.getByRole("button", { name: "Back" }));

    expect(dialog.getByLabelText<HTMLInputElement>("Name").value).toBe(
      "Hiring",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Next: who's in it" }),
    );
    expect(
      dialog.getByRole("button", { name: "Create team with 2 members" }),
    ).toBeDefined();
  });

  it.each([
    ["Design", "Another team is called Design."],
    ["GENERAL", "General is the team everyone is in. Pick another name."],
  ])("doesn't take the name %s", async (name, reason) => {
    const dialog = await openNewTeam();
    await userEvent.type(dialog.getByLabelText("Name"), name);

    expect(await dialog.findByText(reason)).toBeDefined();
    expect(
      dialog.getByRole<HTMLButtonElement>("button", {
        name: "Next: who's in it",
      }).disabled,
    ).toBe(true);
  });

  it("returns to the name when somebody else took it meanwhile", async () => {
    server.use(
      http.post(TEAMS_PATH, () =>
        HttpResponse.json(
          {
            detail:
              "Another team in this organization is already called Hiring.",
            code: "team_name_taken",
          },
          { status: 400 },
        ),
      ),
    );
    const dialog = await openNewTeam();
    await goToPeople(dialog);
    await dialog.findByRole("checkbox", { name: "Lee Chen" });
    await userEvent.click(dialog.getByRole("button", { name: "Create team" }));

    expect(
      await dialog.findByText(
        "Another team in this organization is already called Hiring.",
      ),
    ).toBeDefined();
    expect(dialog.getByLabelText<HTMLInputElement>("Name").value).toBe(
      "Hiring",
    );
    expect(route.push).not.toHaveBeenCalled();
  });

  it.each([
    [400, "An organization holds at most 500 workspaces"],
    [503, "Try again in a minute"],
  ])(
    "stays on its second step when making it fails (%i)",
    async (status, detail) => {
      server.use(
        http.post(TEAMS_PATH, () => HttpResponse.json({ detail }, { status })),
      );
      const dialog = await openNewTeam();
      await goToPeople(dialog);
      await tick(dialog, "Lee Chen");
      await userEvent.click(
        dialog.getByRole("button", { name: "Create team with 2 members" }),
      );

      expect(await screen.findByText("Failed to create team")).toBeDefined();
      expect(screen.getByText(detail)).toBeDefined();
      expect(route.push).not.toHaveBeenCalled();
      expect(sent).toEqual([]);
      expect(
        await dialog.findByRole("button", {
          name: "Create team with 2 members",
        }),
      ).toBeDefined();
    },
  );

  it("says who to invite when nobody else is at the organization", async () => {
    serveAcme([NICHOLAS]);
    const dialog = await openNewTeam();
    await goToPeople(dialog);

    expect(await dialog.findByText("Nobody else is at Acme yet")).toBeDefined();
    expect(
      dialog.getByText(
        "Invite people from Members. Then add them from Hiring's own page.",
      ),
    ).toBeDefined();
    expect(dialog.getByRole("button", { name: "Create team" })).toBeDefined();
  });

  it("says over the new team's members who couldn't be added, and tries again", async () => {
    refused = [LEE.id];
    const dialog = await openNewTeam();
    await goToPeople(dialog);
    await tick(dialog, "Nadia Rahman", "Lee Chen");
    await userEvent.click(
      dialog.getByRole("button", { name: "Create team with 3 members" }),
    );
    await waitFor(() => expect(route.push).toHaveBeenCalled());
    expect(screen.queryByText("Hiring is ready")).toBeNull();

    openMembers();
    expect(await screen.findByText("Lee couldn't be added")).toBeDefined();
    expect(
      screen.getByText(/Hiring was made with 2 of its 3 members/),
    ).toBeDefined();
    expect(screen.getByText("Team admin · made it just now")).toBeDefined();
    expect(screen.getByText("Added just now")).toBeDefined();

    sent = [];
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByText("Lee still couldn't be added"),
    ).toBeDefined();

    refused = [];
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));

    await waitFor(() =>
      expect(screen.queryByText(/couldn't be added/)).toBeNull(),
    );
    expect(await screen.findByText("Lee Chen")).toBeDefined();
    expect(sent).toEqual([LEE.id, LEE.id]);
  });

  it("doesn't miss somebody again who got in another way and was then removed", async () => {
    await makeTeamWithoutLee();

    const [maker] = members;
    members = [
      maker,
      teamMember(LEE, { is_admin: true, joined_at: new Date() }),
    ];
    readAgain();
    expect(
      await screen.findByText("Team admin · added just now"),
    ).toBeDefined();
    expect(screen.queryByText("Lee couldn't be added")).toBeNull();

    members = [maker];
    readAgain();
    await waitFor(() => expect(screen.queryByText("Lee Chen")).toBeNull());
    expect(screen.queryByText("Lee couldn't be added")).toBeNull();
  });

  it("no longer misses somebody who left the organization", async () => {
    await makeTeamWithoutLee();

    serveOrgMembers(EVERYONE.filter((person) => person !== LEE));
    readAgain();

    await waitFor(() =>
      expect(screen.queryByText("Lee couldn't be added")).toBeNull(),
    );
  });

  it("lists the new team even when the teams can't be read again", async () => {
    const dialog = await openNewTeam();
    await goToPeople(dialog);
    await dialog.findByRole("checkbox", { name: "Lee Chen" });
    server.use(
      http.get(TEAMS_PATH, () =>
        HttpResponse.json({ detail: "no" }, { status: 500 }),
      ),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Create team" }));

    await waitFor(() => expect(route.push).toHaveBeenCalled());
    expect(useOrgTeamStore.getState().teams.map((team) => team.name)).toEqual([
      "Hiring",
    ]);
  });

  it("can't be closed while the team is being made", async () => {
    const made = Promise.withResolvers<void>();
    onTestFinished(() => made.resolve());
    server.use(
      http.post(TEAMS_PATH, async () => {
        await made.promise;
        return HttpResponse.json({ detail: "no" }, { status: 503 });
      }),
    );
    const dialog = await openNewTeam();
    expect(dialog.getByRole("button", { name: "Close" })).toBeDefined();
    await goToPeople(dialog);
    await dialog.findByRole("checkbox", { name: "Lee Chen" });
    await userEvent.click(dialog.getByRole("button", { name: "Create team" }));

    expect(dialog.queryByRole("button", { name: "Close" })).toBeNull();
    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("dialog")).toBeDefined();

    made.resolve();
    expect(await dialog.findByRole("button", { name: "Close" })).toBeDefined();
  });

  it("stays put away when an earlier retry ends after it", async () => {
    await makeTeamWithoutLee();
    const answer = Promise.withResolvers<void>();
    onTestFinished(() => answer.resolve());
    let retries = 0;
    server.use(
      http.post(`${TEAMS_PATH}/:wsId/members`, async () => {
        retries += 1;
        await answer.promise;
        return HttpResponse.json({ detail: "no" }, { status: 500 });
      }),
    );
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(retries).toBe(1));

    // Away from the members and back, where nothing says a retry is under way.
    await userEvent.click(screen.getByRole("tab", { name: "Chats" }));
    await userEvent.click(screen.getByRole("tab", { name: "Members" }));
    await userEvent.click(
      await screen.findByRole("button", { name: "Dismiss" }),
    );
    const ended = vi.fn();
    onTestFinished(useNotAddedStore.subscribe(ended));
    answer.resolve();

    await waitFor(() => expect(ended).toHaveBeenCalled());
    expect(screen.queryByText(/couldn't be added/)).toBeNull();
  });

  it("counts three people, names two, and keeps how the team was made", async () => {
    refused = [LEE.id, GRACE.id, NADIA.id];
    const dialog = await openNewTeam();
    await goToPeople(dialog);
    await tick(
      dialog,
      "Lee Chen",
      "Grace Kim",
      "Nadia Rahman",
      "Elena Petrova",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Create team with 5 members" }),
    );
    await waitFor(() => expect(route.push).toHaveBeenCalled());
    openMembers();
    expect(await screen.findByText("3 people couldn't be added")).toBeDefined();

    refused = [LEE.id, GRACE.id];
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));

    expect(
      await screen.findByText(/^(Lee and Grace|Grace and Lee) still couldn't/),
    ).toBeDefined();
    expect(
      screen.getByText(/Hiring was made with 2 of its 5 members/),
    ).toBeDefined();
  });

  it("puts the note away when asked", async () => {
    await makeTeamWithoutLee();

    await userEvent.click(screen.getByRole("button", { name: "Dismiss" }));

    expect(screen.queryByText("Lee couldn't be added")).toBeNull();
  });

  it("says of nobody that they made it once whoever did has left", async () => {
    const madeAt = new Date();
    hiring = { ...DESIGN, id: HIRING, name: "Hiring", created_at: madeAt };
    members = [
      teamMember(LEE, {
        is_admin: true,
        joined_at: new Date(madeAt.getTime() + 20_000),
      }),
    ];
    openMembers();

    expect(
      await screen.findByText("Team admin · added just now"),
    ).toBeDefined();
    expect(screen.queryByText(/made it/)).toBeNull();
  });

  it("keeps the organization's owner recognizable in a new team", async () => {
    signInAs(ELENA);
    hiring = { ...DESIGN, id: HIRING, name: "Hiring", created_at: new Date() };
    members = [
      teamMember(ELENA, { is_admin: true, joined_at: new Date() }),
      teamMember(NICHOLAS, { joined_at: new Date(Date.now() + 1000) }),
    ];
    openMembers();

    expect(
      await screen.findByText("Added just now · owner of Acme"),
    ).toBeDefined();
  });

  it("calls nothing new when the computer's clock is far behind", async () => {
    const later = new Date(Date.now() + 3_600_000);
    hiring = { ...DESIGN, id: HIRING, name: "Hiring", created_at: later };
    members = [teamMember(NICHOLAS, { is_admin: true, joined_at: later })];
    openMembers();

    expect(
      await screen.findByText(/^Team admin · in Hiring since/),
    ).toBeDefined();
    expect(screen.queryByText(/just now/)).toBeNull();
  });
});
