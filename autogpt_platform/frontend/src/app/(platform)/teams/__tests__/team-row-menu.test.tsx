import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import {
  ELENA,
  GRACE,
  NADIA,
  NICHOLAS,
  PRIYA,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
} from "../[teamId]/__tests__/place";
import AllTeamsPage from "../page";
import { DESIGN, GENERAL, OPS, SECRET } from "./fixtures";
import { settled } from "./settled";

const TEAMS_PATH = "/api/proxy/api/orgs/:orgId/workspaces";

const route = vi.hoisted(() => ({ push: vi.fn() }));

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useRouter: () => ({
      push: route.push,
      replace: vi.fn(),
      prefetch: vi.fn(),
    }),
    usePathname: () => "/teams",
    useSearchParams: () => new URLSearchParams(),
  };
});

let teams: TeamResponse[];
let sent: string[];

function openAllTeams(listed: TeamResponse[]) {
  teams = listed;
  serveTeam();
  server.use(
    http.get(TEAMS_PATH, () => HttpResponse.json(teams)),
    http.patch(`${TEAMS_PATH}/:wsId`, async ({ request, params }) => {
      const changes = (await request.json()) as Partial<TeamResponse>;
      sent.push(`${params.wsId} ${JSON.stringify(changes)}`);
      teams = teams.map((team) =>
        team.id === params.wsId ? { ...team, ...changes } : team,
      );
      return HttpResponse.json(teams.find((team) => team.id === params.wsId));
    }),
    http.post(`${TEAMS_PATH}/:wsId/leave`, ({ params }) => {
      sent.push(`leave ${params.wsId}`);
      teams = teams.map((team) =>
        team.id === params.wsId ? { ...team, is_member: false } : team,
      );
      return new HttpResponse(null, { status: 204 });
    }),
  );
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <>
      <AllTeamsPage />
      <Toaster />
    </>,
    { queryClient },
  );
  return queryClient;
}

function serveJoining() {
  server.use(
    http.post(`${TEAMS_PATH}/:wsId/join`, ({ params }) => {
      teams = teams.map((team) =>
        team.id === params.wsId ? { ...team, is_member: true } : team,
      );
      return HttpResponse.json(teams.find((team) => team.id === params.wsId));
    }),
  );
}

async function openMenu(team: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: `${team} actions` }),
  );
  return within(await screen.findByRole("menu"));
}

beforeEach(() => {
  sent = [];
  route.push.mockClear();
  signInAs(NICHOLAS);
});

afterEach(signOut);

describe("A team's three dots", () => {
  it.each([
    ["the owner", NICHOLAS],
    ["an admin", ELENA],
  ])("are on every team for %s", async (_who, person) => {
    signInAs(person);
    openAllTeams([GENERAL, DESIGN, OPS, SECRET]);

    for (const name of ["General", "Design", "Ops", "Secret"]) {
      expect(
        await screen.findByRole("button", { name: `${name} actions` }),
      ).toBeDefined();
    }
  });

  it.each([
    ["a member", GRACE],
    ["a billing manager", PRIYA],
  ])("are on no team for %s", async (_who, person) => {
    signInAs(person);
    const queryClient = openAllTeams([GENERAL, DESIGN, OPS]);

    await screen.findByRole("region", { name: "Your teams" });
    await settled(queryClient);
    expect(screen.queryByRole("button", { name: / actions$/ })).toBeNull();
  });

  it("are on their own team for a team admin", async () => {
    signInAs(NADIA);
    openAllTeams([GENERAL, { ...DESIGN, is_team_admin: true }, OPS]);

    expect(
      await screen.findByRole("button", { name: "Design actions" }),
    ).toBeDefined();
    expect(screen.getAllByRole("button", { name: / actions$/ })).toHaveLength(
      1,
    );
  });

  it("open a team's settings over the list, which follows", async () => {
    openAllTeams([GENERAL, DESIGN]);
    const menu = await openMenu("Design");
    await userEvent.click(
      menu.getByRole("menuitem", { name: "Team settings" }),
    );

    const dialog = within(
      await screen.findByRole("dialog", { name: "Design settings" }),
    );
    await userEvent.type(dialog.getByLabelText("Name"), " and brand");
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    expect(
      await screen.findByRole("listitem", { name: "Design and brand" }),
    ).toBeDefined();
    expect(sent).toEqual([`${DESIGN.id} {"name":"Design and brand"}`]);
  });

  it("never send a purpose that somebody outside a private team can't read", async () => {
    openAllTeams([GENERAL, SECRET]);
    const menu = await openMenu("Secret");
    expect(menu.queryByRole("menuitem", { name: "Leave" })).toBeNull();
    await userEvent.click(
      menu.getByRole("menuitem", { name: "Team settings" }),
    );

    const dialog = within(await screen.findByRole("dialog"));
    expect(
      dialog.getByText("Only its members see what it's for."),
    ).toBeDefined();
    expect(dialog.queryByLabelText("What is it for?")).toBeNull();
    await userEvent.click(
      dialog.getByRole("radio", { name: "Anyone at Acme" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    await userEvent.click(
      await screen.findByRole("button", { name: "Open Secret" }),
    );

    await waitFor(() =>
      expect(sent).toEqual([`${SECRET.id} {"join_policy":"OPEN"}`]),
    );
  });

  it("lead to a team's members", async () => {
    openAllTeams([GENERAL, DESIGN]);
    const menu = await openMenu("Design");

    expect(
      menu.getByRole("menuitem", { name: "Members" }).getAttribute("href"),
    ).toBe("/teams/team-design?tab=members");
  });

  it("add people to a private team whose page doesn't open for the reader", async () => {
    openAllTeams([GENERAL, SECRET]);
    const menu = await openMenu("Secret");
    expect(
      menu.getAllByRole("menuitem").map((item) => item.textContent),
    ).toEqual(["Team settings", "Add people"]);
    await userEvent.click(menu.getByRole("menuitem", { name: "Add people" }));

    const dialog = within(
      await screen.findByRole("dialog", { name: "Add people to Secret" }),
    );
    expect(
      await dialog.findByRole("checkbox", { name: /^Elena Petrova/ }),
    ).toBeDefined();
  });

  it("keep their dialog when the team leaves the list meanwhile", async () => {
    signInAs(NADIA);
    const queryClient = openAllTeams([
      GENERAL,
      { ...DESIGN, join_policy: "PRIVATE", is_team_admin: true },
    ]);
    const menu = await openMenu("Design");
    await userEvent.click(menu.getByRole("menuitem", { name: "Leave" }));
    expect(
      await screen.findByRole("button", { name: "Stay in Design" }),
    ).toBeDefined();

    teams = [GENERAL];
    await queryClient.invalidateQueries();
    await waitFor(() =>
      expect(
        screen.queryByRole("listitem", { name: "Design", hidden: true }),
      ).toBeNull(),
    );
    expect(
      screen.getByRole("button", { name: "Stay in Design" }),
    ).toBeDefined();
  });

  it("leave a team after the same question as on its page", async () => {
    openAllTeams([GENERAL, DESIGN]);
    const menu = await openMenu("Design");
    await userEvent.click(menu.getByRole("menuitem", { name: "Leave" }));

    const dialog = within(
      await screen.findByRole("dialog", { name: "Leave Design?" }),
    );
    await dialog.findByText("They stay with the team");
    await userEvent.click(
      dialog.getByRole("button", { name: "Leave and delete these" }),
    );

    expect(await screen.findByText("You left Design")).toBeDefined();
    expect(sent).toEqual([`leave ${DESIGN.id}`]);
    const others = within(
      await screen.findByRole("region", { name: "Teams you can join" }),
    );
    expect(others.getByRole("listitem", { name: "Design" })).toBeDefined();
    expect(route.push).not.toHaveBeenCalled();
  });

  it("ask a team's only team admin for the next one, or for somebody else first", async () => {
    signInAs(NADIA);
    const team = { ...DESIGN, is_team_admin: true };
    openAllTeams([GENERAL, team]);
    let menu = await openMenu("Design");
    await userEvent.click(menu.getByRole("menuitem", { name: "Leave" }));
    expect(
      await screen.findByRole("dialog", {
        name: "Who is Design's next team admin?",
      }),
    ).toBeDefined();
    await userEvent.click(
      await screen.findByRole("button", { name: "Stay in Design" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    server.use(
      http.get(`${TEAMS_PATH}/:wsId/members`, () =>
        HttpResponse.json([teamMember(NADIA, { is_admin: true })]),
      ),
    );
    menu = await openMenu("Design");
    await userEvent.click(menu.getByRole("menuitem", { name: "Leave" }));
    expect(
      await screen.findByText(
        /You're the only one in Design, so you can't leave yet/,
      ),
    ).toBeDefined();
  });

  it("stand after Join, and leave a team joined a moment ago", async () => {
    serveJoining();
    openAllTeams([GENERAL, OPS]);
    const row = within(await screen.findByRole("listitem", { name: "Ops" }));
    await row.findByRole("button", { name: "Ops actions" });
    expect(
      row
        .getAllByRole("button")
        .map((button) => button.getAttribute("aria-label")),
    ).toEqual(["Join Ops", "Ops actions"]);

    await userEvent.click(row.getByRole("button", { name: "Join Ops" }));
    expect(await row.findByText("Joined")).toBeDefined();
    const menu = await openMenu("Ops");
    await userEvent.click(menu.getByRole("menuitem", { name: "Leave" }));
    // Off until the dialog knows what goes.
    const leave = await screen.findByRole<HTMLButtonElement>("button", {
      name: "Leave and delete these",
    });
    await waitFor(() => expect(leave.disabled).toBe(false));
    await userEvent.click(leave);

    expect(await row.findByRole("button", { name: "Join Ops" })).toBeDefined();
    expect(sent).toEqual([`leave ${OPS.id}`]);
  });

  it("make a team joined a moment ago private, which is then one of theirs", async () => {
    serveJoining();
    openAllTeams([GENERAL, OPS]);
    await userEvent.click(
      await screen.findByRole("button", { name: "Join Ops" }),
    );
    expect(await screen.findByText("Joined")).toBeDefined();

    const menu = await openMenu("Ops");
    await userEvent.click(
      menu.getByRole("menuitem", { name: "Team settings" }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    await userEvent.click(
      dialog.getByRole("radio", { name: "Only people who are added" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));
    await userEvent.click(
      await screen.findByRole("button", { name: "Make Ops private" }),
    );

    const own = within(
      await screen.findByRole("region", { name: "Your teams" }),
    );
    const row = within(await own.findByRole("listitem", { name: "Ops" }));
    expect(row.getByText("Private")).toBeDefined();
    expect(row.queryByText("Joined")).toBeNull();
    expect(
      screen.queryByRole("region", { name: "Private teams you're not in" }),
    ).toBeNull();
  });

  it("don't offer to leave General", async () => {
    openAllTeams([GENERAL, DESIGN]);
    const menu = await openMenu("General");

    expect(
      menu.getAllByRole("menuitem").map((item) => item.textContent),
    ).toEqual(["Team settings", "Members"]);
  });
});
