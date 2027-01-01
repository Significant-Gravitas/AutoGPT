import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { tabTitle } from "@/tests/integrations/tab-title";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import {
  ELENA,
  EVERYONE,
  GRACE,
  NICHOLAS,
  orgMember,
  serveTeam,
  signInAs,
  signOut,
} from "../[teamId]/__tests__/place";
import AllTeamsPage from "../page";
import {
  DESIGN,
  GENERAL,
  OPS,
  ORG_ID,
  ORG_NAME,
  SECRET,
  openCompany,
  withAdmins,
} from "./fixtures";
import { settled } from "./settled";

const TEAMS_PATH = "/api/proxy/api/orgs/:orgId/workspaces";

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
    usePathname: () => "/teams",
    useSearchParams: () => new URLSearchParams(),
    notFound: () => {
      throw new Error("NEXT_NOT_FOUND");
    },
  };
});

let teams: TeamResponse[];

function listTeams(listed: TeamResponse[]) {
  teams = listed;
  const asked: URLSearchParams[] = [];
  server.use(
    http.get(TEAMS_PATH, ({ request }) => {
      asked.push(new URL(request.url).searchParams);
      return HttpResponse.json(teams);
    }),
    http.post(`${TEAMS_PATH}/:wsId/join`, ({ params }) => {
      teams = teams.map((team) =>
        team.id === params.wsId
          ? { ...team, is_member: true, member_count: team.member_count + 1 }
          : team,
      );
      return HttpResponse.json(teams.find((team) => team.id === params.wsId));
    }),
  );
  return asked;
}

function openPage(queryClient?: QueryClient) {
  return render(
    <>
      <AllTeamsPage />
      <Toaster />
    </>,
    { queryClient },
  );
}

async function group(name: string) {
  return within(await screen.findByRole("region", { name }));
}

function rowNames(list: Awaited<ReturnType<typeof group>>) {
  return list
    .getAllByRole("listitem")
    .map((item) => item.getAttribute("aria-label"));
}

beforeEach(() => {
  signInAs(GRACE);
  serveTeam();
});

afterEach(signOut);

describe("All teams", () => {
  it("opens with the organization, and sorts a member's teams into theirs and the ones to join", async () => {
    const asked = listTeams([OPS, DESIGN, GENERAL]);
    const queryClient = new QueryClient();
    openPage(queryClient);

    const own = await group("Your teams");
    await settled(queryClient);
    expect(rowNames(own)).toEqual(["General", "Design"]);
    expect(own.getByText("2")).toBeDefined();
    expect(
      screen.getByRole("heading", { level: 1, name: "Acme" }),
    ).toBeDefined();
    // Not how many teams: private ones aren't shown to a member.
    expect(screen.getByText("12 members")).toBeDefined();

    const open = await group("Teams you can join");
    expect(rowNames(open)).toEqual(["Ops"]);
    expect(
      open.getByText(
        "Join a team to use its workflows and start chats in it. Its members will see that you joined.",
      ),
    ).toBeDefined();
    expect(
      screen.queryByRole("region", { name: "Private teams you're not in" }),
    ).toBeNull();
    expect(screen.queryByRole("button", { name: "New team" })).toBeNull();
    expect(asked.at(-1)?.get("detail")).toBe("full");
  });

  it("leads everybody to the workflows no team has", async () => {
    listTeams([GENERAL, DESIGN]);
    openPage();

    await group("Your teams");
    expect(
      screen.getByText(
        "Workflows that belong to all of Acme, not to one team. Anyone here can run and change them.",
      ),
    ).toBeDefined();
    // One is for a phone, where the whole band is the link.
    for (const name of ["Open", "Open company-wide workflows"]) {
      expect(screen.getByRole("link", { name }).getAttribute("href")).toBe(
        "/library?tab=company-wide",
      );
    }
  });

  it("says what each team is for, or how much it holds", async () => {
    listTeams([
      GENERAL,
      { ...DESIGN, description: "Brand, product and launch work" },
      { ...OPS, is_member: true, workflow_count: 1 },
    ]);
    openPage();

    const own = await group("Your teams");
    const row = (name: string) =>
      within(own.getByRole("listitem", { name })).getAllByText(/./);
    const words = (name: string) => row(name).map((node) => node.textContent);
    expect(words("General")).toContain("The team everyone at Acme is in");
    expect(words("General")).toContain("Everyone");
    expect(words("Design")).toContain("Brand, product and launch work");
    expect(words("Design")).toContain("9 members");
    expect(words("Design")).toContain("6 workflows");
    // In its own column, and under the name on a phone.
    expect(words("Ops").filter((text) => text === "1 workflow")).toHaveLength(
      2,
    );
  });

  it("opens a team from anywhere on its row, joined or not", async () => {
    listTeams([GENERAL, DESIGN, OPS]);
    openPage();

    await group("Your teams");
    expect(
      screen.getByRole("link", { name: "Design" }).getAttribute("href"),
    ).toBe(`/teams/${DESIGN.id}`);
    expect(screen.getByRole("link", { name: "Ops" }).getAttribute("href")).toBe(
      `/teams/${OPS.id}`,
    );
  });

  it.each([
    ["the owner", NICHOLAS],
    ["an admin", ELENA],
  ])(
    "shows %s the private teams they aren't in, without a Join",
    async (_who, person) => {
      signInAs(person);
      listTeams(withAdmins([GENERAL, DESIGN, OPS, SECRET]));
      openPage();

      const others = await group("Private teams you're not in");
      expect(rowNames(others)).toEqual(["Secret"]);
      expect(others.getByText("Private")).toBeDefined();
      expect(
        others.getByText("You're not in it. You can add people and change it."),
      ).toBeDefined();
      expect(others.queryByRole("button", { name: /^Join / })).toBeNull();
      expect(others.getByRole("link").getAttribute("href")).toBe(
        `/teams/${SECRET.id}`,
      );
      expect(
        await screen.findByRole("button", { name: "New team" }),
      ).toBeDefined();
    },
  );

  it("keeps a team just joined where it was until the page opens again", async () => {
    listTeams([GENERAL, DESIGN, OPS]);
    const page = openPage();

    const open = await group("Teams you can join");
    await userEvent.click(open.getByRole("button", { name: "Join Ops" }));

    expect(await screen.findByText("You joined Ops")).toBeDefined();
    expect(screen.getByText("It's with your teams now.")).toBeDefined();
    expect(await open.findByText("Joined")).toBeDefined();
    expect(open.queryByRole("button")).toBeNull();
    expect(open.getByText("0")).toBeDefined();
    expect(rowNames(await group("Your teams"))).toEqual(["General", "Design"]);
    await waitFor(() =>
      expect(useOrgTeamStore.getState().teams.map((each) => each.id)).toContain(
        OPS.id,
      ),
    );

    page.unmount();
    openPage();
    await waitFor(async () =>
      expect(rowNames(await group("Your teams"))).toEqual([
        "General",
        "Design",
        "Ops",
      ]),
    );
  });

  it("offers to join again when joining fails", async () => {
    listTeams([GENERAL, OPS]);
    server.use(
      http.post(`${TEAMS_PATH}/:wsId/join`, () =>
        HttpResponse.json({ detail: "Ops is private now." }, { status: 403 }),
      ),
    );
    openPage();

    const open = await group("Teams you can join");
    await userEvent.click(open.getByRole("button", { name: "Join Ops" }));

    expect(await screen.findByText("Couldn't join the team")).toBeDefined();
    expect(screen.getByText("Ops is private now.")).toBeDefined();
    expect(await open.findByRole("button", { name: "Join Ops" })).toBeDefined();
    expect(open.queryByText("Joined")).toBeNull();
  });

  it("keeps the organization on screen when the teams can't be loaded", async () => {
    listTeams([GENERAL, DESIGN]);
    server.use(
      http.get(
        TEAMS_PATH,
        () => HttpResponse.json({ detail: "no" }, { status: 400 }),
        { once: true },
      ),
    );
    openPage();

    expect(await screen.findByText("Couldn't load the teams.")).toBeDefined();
    expect(
      screen.getByRole("heading", { level: 1, name: "Acme" }),
    ).toBeDefined();
    expect(screen.getByText("12 members")).toBeDefined();
    await userEvent.click(screen.getByRole("button", { name: "Try Again" }));
    expect(rowNames(await group("Your teams"))).toEqual(["General", "Design"]);
  });
});

describe("All teams with only General", () => {
  function servePeople(admins: string[]) {
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/members", () =>
        HttpResponse.json([
          ...admins.map((name) =>
            orgMember({
              id: `user-${name}`,
              name: `${name} Example`,
              email: `${name}@acme.test`,
              role: { is_admin: true },
            }),
          ),
          ...EVERYONE.map(orgMember),
        ]),
      ),
    );
  }

  it("tells a member what a team is, and who can start one", async () => {
    listTeams([GENERAL]);
    openPage();

    expect(rowNames(await group("Teams"))).toEqual(["General"]);
    expect(
      await screen.findByText("Nicholas or Elena can start one."),
    ).toBeDefined();
    // There may be private ones, which a member isn't shown.
    expect(screen.getByText("No other teams you can join yet")).toBeDefined();
    expect(screen.getByText("12 members")).toBeDefined();
    expect(screen.queryByText(/1 team$/)).toBeNull();
  });

  it.each([
    [["Jonas", "Mei"], "Nicholas, Jonas, Mei or Elena can start one."],
    [
      ["Jonas", "Mei", "Sam"],
      "Nicholas, Jonas, Mei or another admin can start one.",
    ],
  ])("names no more than four of them (%s)", async (admins, line) => {
    servePeople(admins);
    listTeams([GENERAL]);
    openPage();

    expect(await screen.findByText(line)).toBeDefined();
  });

  it("leaves that out for someone who can start one", async () => {
    signInAs(NICHOLAS);
    listTeams([GENERAL]);
    openPage();

    expect(
      await screen.findByRole("button", { name: "New team" }),
    ).toBeDefined();
    expect(await screen.findByText("No other teams yet")).toBeDefined();
    expect(screen.getByText("12 members · 1 team")).toBeDefined();
    expect(screen.queryByText(/can start one/)).toBeNull();
  });
});

describe("What the organization says about itself", () => {
  it("stands in the head, for everybody", async () => {
    serveTeam({ about: "Tools for small shops" });
    listTeams([GENERAL, DESIGN]);
    openPage();

    const about = await screen.findByRole("region", { name: "About Acme" });
    expect(within(about).getByText("Tools for small shops")).toBeDefined();
  });

  it("leaves nothing in its place when nothing is written", async () => {
    listTeams([GENERAL, DESIGN]);
    const queryClient = new QueryClient();
    openPage(queryClient);

    expect(await screen.findByText("12 members")).toBeDefined();
    await settled(queryClient);
    expect(screen.queryByRole("region", { name: "About Acme" })).toBeNull();
  });
});

describe("All teams while the workspace loads", () => {
  it("already names its tab", async () => {
    openCompany();
    useOrgTeamStore.setState({ isLoaded: false });
    render(<AllTeamsPage />);

    await waitFor(() =>
      expect(tabTitle()).toBe(`All teams · ${ORG_NAME} – AutoGPT Platform`),
    );
  });
});

describe("All teams outside a company", () => {
  it("is not found with organizations off", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    const asked = listTeams([GENERAL]);

    expect(() => render(<AllTeamsPage />)).toThrow("NEXT_NOT_FOUND");
    expect(asked).toHaveLength(0);
  });

  it("is not found in somebody else's personal organization", () => {
    openCompany(true);
    useOrgTeamStore.setState({ personalOrgID: "org-own" });
    const asked = listTeams([GENERAL]);

    expect(() => render(<AllTeamsPage />)).toThrow("NEXT_NOT_FOUND");
    expect(asked).toHaveLength(0);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(ORG_ID);
  });
});
