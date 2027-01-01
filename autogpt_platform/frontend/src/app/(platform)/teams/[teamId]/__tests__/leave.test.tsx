import userEvent from "@testing-library/user-event";
import { http, HttpResponse, type RequestHandler } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1ListUserGraphsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { GraphMeta } from "@/app/api/__generated__/models/graphMeta";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { TEAM_HEADER_NAME } from "@/services/org-team/header-names";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import { useOrgTeamStore } from "@/services/org-team/store";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL, ORG_ID } from "../../__tests__/fixtures";
import { renderPage } from "../../__tests__/render-page";
import TeamPlacePage from "../page";
import {
  DESIGN_MEMBERS,
  GRACE,
  LEE,
  NADIA,
  NICHOLAS,
  apiKey,
  chat,
  expert,
  file,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
} from "./place";

const TEAM_PATH = "/api/proxy/api/orgs/:orgId/workspaces/:wsId";

const route = vi.hoisted(() => ({ push: vi.fn() }));

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useParams: () => ({ teamId: "team-design" }),
    useRouter: () => ({
      push: route.push,
      replace: vi.fn(),
      prefetch: vi.fn(),
    }),
    usePathname: () => "/teams/team-design",
    useSearchParams: () => new URLSearchParams(),
  };
});

interface Place extends NonNullable<Parameters<typeof serveTeam>[0]> {
  // The workflows themselves, archived ones too: the library lists its own.
  made?: GraphMeta[];
}

/** A workflow in Design. `owner`: null when it is the team's. */
function made(name: string, owner: string | null): GraphMeta {
  return {
    id: `g-${name}`,
    version: 1,
    name,
    description: "",
    user_id: owner,
    owner_type: owner ? "USER" : "TEAM",
    created_at: new Date("2026-06-01T10:00:00Z"),
    organization_id: ORG_ID,
    team_id: DESIGN.id,
  };
}

let sent: string[];

/** Design's page, from which this person can leave. */
function openPage(place: Place = {}, ...answers: RequestHandler[]) {
  let team: TeamResponse = place.team ?? DESIGN;
  let members: TeamMemberResponse[] = place.members ?? DESIGN_MEMBERS;
  serveTeam(place);
  server.use(
    getGetV1ListUserGraphsMockHandler(place.made ?? []),
    http.get(TEAM_PATH, () => HttpResponse.json(team)),
    http.get(`${TEAM_PATH}/members`, () => HttpResponse.json(members)),
    http.patch(`${TEAM_PATH}/members/:uid`, async ({ params }) => {
      sent.push(`admin ${params.uid}`);
      members = members.map((each) =>
        each.user_id === params.uid ? { ...each, is_admin: true } : each,
      );
      return HttpResponse.json(teamMember(LEE, { is_admin: true }));
    }),
    http.post(`${TEAM_PATH}/leave`, () => {
      sent.push("leave");
      team = { ...team, is_member: false };
      const { user } = useAuthStore.getState();
      members = members.filter((each) => each.user_id !== user?.id);
      return new HttpResponse(null, { status: 204 });
    }),
    getGetV2ListWorkspacesMockHandler(() => [GENERAL, team]),
    ...answers,
  );
  renderPage(
    <>
      <TeamPlacePage />
      <Toaster />
    </>,
  );
}

async function openLeave(name = "Leave Design") {
  await userEvent.click(await screen.findByRole("button", { name }));
  return within(await screen.findByRole("dialog"));
}

async function lines(dialog: Awaited<ReturnType<typeof openLeave>>) {
  await dialog.findByText("They stay with the team");
  return dialog.getAllByRole("listitem").map((line) => line.textContent);
}

/** The server's rule: within a team only its team admins may ask for keys. */
function serveKeysAsMember(keys: ReturnType<typeof apiKey>[]) {
  server.use(
    http.get("/api/proxy/api/api-keys", ({ request }) =>
      request.headers.has(TEAM_HEADER_NAME)
        ? HttpResponse.json({ detail: "no" }, { status: 403 })
        : HttpResponse.json(keys),
    ),
  );
}

beforeEach(() => {
  sent = [];
  route.push.mockClear();
  signInAs(GRACE);
});

afterEach(signOut);

describe("Leaving a team", () => {
  it("says line by line what goes and what stays, then leaves", async () => {
    syncMemberTeams(ORG_ID, [GENERAL, DESIGN]);
    openPage({
      experts: [expert("Alex")],
      chats: [
        chat({ id: "a" }),
        chat({ id: "b", expert_id: "expert-alex" }),
        chat({ id: "c" }),
      ],
      files: [file("logo.png"), file("notes.txt")],
      keys: [apiKey({ team_id_restriction: DESIGN.id })],
    });
    expect(
      await screen.findByText(
        "Deletes what is in this box, and more. You'll see the list first.",
      ),
    ).toBeDefined();

    const dialog = await openLeave();
    expect(
      dialog.getByRole("heading", { name: "Leave Design?" }),
    ).toBeDefined();
    expect(await lines(dialog)).toEqual([
      "3 chats, with Otto and 1 otherDeleted",
      "2 files you made or added here, and their foldersSee them first, to keep a copyDeleted",
      "Your runs, schedules, triggers, templates, workflow folders and open approvals hereDeleted",
      "Alex, your own expert hereWith Alex's routines, memory and skills.Deleted",
      "Workflows you added from the Marketplace hereYou can add them again.Deleted",
      "API keys you made for DesignAnything built on them stops working.Deleted",
      "Workflows you made in DesignThey stay with the teamKept",
    ]);
    expect(
      dialog
        .getByRole("link", { name: "See them first, to keep a copy" })
        .getAttribute("href"),
    ).toBe("/artifacts?teamId=team-design");
    expect(
      dialog.getByText(
        "Design is open, so you can join again. What's deleted doesn't come back.",
      ),
    ).toBeDefined();
    expect(dialog.queryByText(/undo/)).toBeNull();
    expect(sent).toEqual([]);

    await userEvent.click(
      dialog.getByRole("button", { name: "Leave and delete these" }),
    );

    expect(await screen.findByText("You left Design")).toBeDefined();
    expect(sent).toEqual(["leave"]);
    expect(route.push).toHaveBeenCalledWith("/teams");
    await waitFor(() =>
      expect(useOrgTeamStore.getState().teams.map((each) => each.id)).toEqual([
        GENERAL.id,
      ]),
    );
    expect(await screen.findByText("You're not in Design")).toBeDefined();
  });

  it("names the keys of a plain member who made them as a team admin, whatever team is open", async () => {
    useOrgTeamStore.setState({ activeTeamID: GENERAL.id });
    openPage();
    serveKeysAsMember([
      apiKey({ team_id_restriction: DESIGN.id, status: "SUSPENDED" }),
    ]);

    expect(await lines(await openLeave())).toContain(
      "API keys you made for DesignAnything built on them stops working.Deleted",
    );
  });

  it("names no keys to a member who has none", async () => {
    useOrgTeamStore.setState({ activeTeamID: GENERAL.id });
    openPage();
    serveKeysAsMember([apiKey({ team_id_restriction: GENERAL.id })]);

    const dialog = await openLeave();
    expect(await lines(dialog)).toHaveLength(6);
    expect(dialog.queryByText(/API keys/)).toBeNull();
  });

  it("names experts the person fired, which may have been here", async () => {
    openPage({ experts: [expert("Alex")] });
    server.use(
      getListExpertIdentitiesMockHandler([
        expert("Alex"),
        { ...expert("Quinn"), is_archived: true },
      ]),
    );
    expect(await lines(await openLeave())).toContain(
      "Alex, your own expert hereWith Alex's routines, memory and skills. And any you fired here.Deleted",
    );
  });

  it("doesn't say there are no experts when the person fired one", async () => {
    openPage();
    server.use(
      getListExpertIdentitiesMockHandler([
        { ...expert("Quinn"), is_archived: true },
      ]),
    );
    expect(await lines(await openLeave())).toContain(
      "Any experts you fired hereWith their routines, memory and skills.Deleted",
    );
  });

  it("keeps the team's own workflows, also when nobody else is in it", async () => {
    openPage({
      team: { ...DESIGN, member_count: 1 },
      members: [teamMember(GRACE)],
      made: [made("Brand audit", null)],
    });
    const fates = await lines(await openLeave());

    expect(fates).toContain(
      "Workflows you made in DesignThey stay with the teamKept",
    );
    expect(fates.join()).not.toContain("not the team's");
  });

  it.each([
    [
      "goes to the owner",
      GRACE,
      "Nobody else is in the team to keep it. It is deleted with its Marketplace listing. If other people still use it, it goes to Nicholas, who owns Acme, with its listing.",
    ],
    [
      "isn't said to the owner",
      NICHOLAS,
      "Nobody else is in the team to keep it. It is deleted with its Marketplace listing.",
    ],
  ])(
    "deletes the person's own workflows in a team nobody else is in: what others use %s",
    async (_what, person, sentence) => {
      signInAs(person);
      openPage({
        team: { ...DESIGN, member_count: 1 },
        members: [teamMember(person)],
        made: [made("Brand audit", null), made("From before", person.id)],
      });

      expect((await lines(await openLeave())).slice(-2)).toEqual([
        "Workflows you made in DesignThey stay with the teamKept",
        `From before, which is yours, not the team's${sentence}Deleted`,
      ]);
    },
  );

  it.each([
    [["Alt text", "Banners"], "Alt text and Banners"],
    [
      ["Alt text", "Banners", "Captions", "Drafts"],
      "Alt text, Banners and 2 others",
    ],
  ])("names the person's own workflows (%s)", async (names, named) => {
    openPage({
      team: { ...DESIGN, member_count: 1 },
      members: [teamMember(GRACE)],
      made: names.map((name) => made(name, GRACE.id)),
    });

    expect((await lines(await openLeave())).at(-1)).toContain(
      `${named}, which are yours, not the team'sNobody else is in the team to keep them. They are deleted with their Marketplace listings. Any that other people still use go to Nicholas, who owns Acme, with their listings.`,
    );
  });

  it("says nothing of them while somebody else is there to take them over", async () => {
    openPage({ made: [made("From before", GRACE.id)] });

    expect((await lines(await openLeave())).join()).not.toContain(
      "not the team's",
    );
  });

  it.each([
    [
      ["From before"],
      "It is deleted with its Marketplace listing. If somebody else owns Acme, that person gets it when other people still use it, with its listing.",
    ],
    [
      ["From before", "Drafts"],
      "They are deleted with their Marketplace listings. If somebody else owns Acme, that person gets any that other people still use, with their listings.",
    ],
  ])(
    "promises nothing when nobody knows who owns the organization, which may be the reader (%s)",
    async (names, sentences) => {
      openPage(
        {
          team: { ...DESIGN, member_count: 1 },
          members: [teamMember(GRACE)],
          made: names.map((name) => made(name, GRACE.id)),
        },
        http.get("/api/proxy/api/orgs/:orgId/members", () =>
          HttpResponse.json({ detail: "no" }, { status: 400 }),
        ),
      );

      expect((await lines(await openLeave())).at(-1)).toContain(sentences);
    },
  );

  it.each([
    [
      "can't be read",
      () => HttpResponse.json({ detail: "no" }, { status: 400 }),
    ],
    [
      "have one without a name",
      () => HttpResponse.json([made("  ", GRACE.id)]),
    ],
    [
      "are more than the server sends at once",
      () =>
        HttpResponse.json(
          Array.from({ length: 250 }, (_, index) => made(`W ${index}`, null)),
        ),
    ],
  ])("warns of them when the team's workflows %s", async (_why, answer) => {
    openPage({
      team: { ...DESIGN, member_count: 1 },
      members: [teamMember(GRACE)],
    });
    server.use(http.get("/api/proxy/api/graphs", answer));

    expect((await lines(await openLeave())).join()).toContain(
      "Workflows in Design that are yours, not the team's",
    );
  });

  it("doesn't name keys that go on working", async () => {
    openPage({
      keys: [
        apiKey({ team_id_restriction: null }),
        apiKey({ team_id_restriction: DESIGN.id, status: "REVOKED" }),
      ],
    });

    const dialog = await openLeave();
    expect(await lines(dialog)).toHaveLength(6);
    expect(dialog.queryByText(/API keys/)).toBeNull();
  });

  it("says what there is none of, and who lets you back into a private team", async () => {
    openPage({ team: { ...DESIGN, join_policy: "PRIVATE" } });

    const dialog = await openLeave();
    expect(await lines(dialog)).toEqual([
      "No chats here",
      "No files here",
      "Your runs, schedules, triggers, templates, workflow folders and open approvals hereDeleted",
      "No experts of your own here",
      "Workflows you added from the Marketplace hereYou can add them again.Deleted",
      "Workflows you made in DesignThey stay with the teamKept",
    ]);
    expect(
      dialog.getByText(
        "Design is private, so a team admin would have to add you again. What's deleted doesn't come back.",
      ),
    ).toBeDefined();

    await userEvent.click(
      dialog.getByRole("button", { name: "Stay in Design" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(sent).toEqual([]);
  });

  it("doesn't wait for who owns the organization when that isn't said", async () => {
    openPage();
    const answer = Promise.withResolvers<void>();
    onTestFinished(() => answer.resolve());
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/members", async () => {
        await answer.promise;
        return HttpResponse.json([]);
      }),
    );

    expect(await lines(await openLeave())).toHaveLength(6);
  });

  it("never says there is nothing when it couldn't be read", async () => {
    openPage({ hasMoreFiles: true });
    const broken = () => HttpResponse.json({ detail: "no" }, { status: 500 });
    server.use(
      http.get("/api/proxy/api/chat/sessions", broken),
      http.get("/api/proxy/api/experts", broken),
      http.get("/api/proxy/api/api-keys", broken),
    );

    const dialog = await openLeave();
    const [chats, files, , experts, , keys] = await lines(dialog);
    expect(chats).toBe("Your chats hereDeleted");
    expect(files).toContain(
      "100 or more files you made or added here, and their folders",
    );
    expect(experts).toBe(
      "Your own experts hereWith their routines, memory and skills.Deleted",
    );
    expect(keys).toContain("API keys you made for Design");
  });

  it("speaks of a single file as one", async () => {
    openPage({ files: [file("logo.png")] });

    expect((await lines(await openLeave()))[1]).toContain(
      "1 file you made or added here, and its folder",
    );
  });

  it("names two of many experts, and counts the rest", async () => {
    openPage({ experts: ["Alex", "Quinn", "Casey", "Remy"].map(expert) });

    expect(await lines(await openLeave())).toContain(
      "Alex, Quinn and 2 others, your own experts hereWith their routines, memory and skills.Deleted",
    );
  });

  it("stays open when leaving fails", async () => {
    openPage();
    server.use(
      http.post(`${TEAM_PATH}/leave`, () =>
        HttpResponse.json({ detail: "Try again in a minute" }, { status: 503 }),
      ),
    );

    const dialog = await openLeave();
    await lines(dialog);
    await userEvent.click(
      dialog.getByRole("button", { name: "Leave and delete these" }),
    );

    expect(await screen.findByText("Couldn't leave the team")).toBeDefined();
    expect(screen.getByText("Try again in a minute")).toBeDefined();
    expect(route.push).not.toHaveBeenCalled();
    expect(
      dialog.getByRole("button", { name: "Stay in Design" }),
    ).toBeDefined();
  });

  it("leaves a long name out of its sentences", async () => {
    openPage({
      team: { ...DESIGN, name: "International Partnerships and Alliances" },
    });

    const dialog = await openLeave("Leave this team");
    expect(
      dialog.getByRole("heading", { name: "Leave this team?" }),
    ).toBeDefined();
    expect(await lines(dialog)).toContain(
      "Workflows you made in this teamThey stay with the teamKept",
    );
    expect(dialog.getByText(/^This team is open/)).toBeDefined();
    expect(
      dialog.getByRole("button", { name: "Stay in the team" }),
    ).toBeDefined();
  });

  it("isn't offered in General", async () => {
    openPage({ team: { ...GENERAL, id: DESIGN.id } });

    expect(
      await screen.findByText(
        "Everyone at Acme is in General, so there is no leaving it.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Leave/ })).toBeNull();
  });
});

describe("A team's only team admin", () => {
  beforeEach(() => signInAs(NADIA));

  it("makes somebody else one, and can then leave", async () => {
    openPage({ team: { ...DESIGN, is_team_admin: true } });
    expect(
      await screen.findByText(
        /You're Design's only team admin, so you can't leave yet/,
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Leave Design" })).toBeNull();

    const dialog = await openLeave("Pick the next team admin");
    expect(
      dialog.getByRole("heading", { name: "Who is Design's next team admin?" }),
    ).toBeDefined();
    // Whoever has been in the team longest, and Acme's owner last.
    expect(
      dialog
        .getAllByRole("radio")
        .map((radio) => radio.getAttribute("aria-label")),
    ).toEqual(["Lee Chen", "Grace Kim", "Nicholas"]);
    expect(dialog.getByText("Owner of Acme")).toBeDefined();

    await userEvent.click(dialog.getByRole("radio", { name: "Grace Kim" }));
    await userEvent.click(
      dialog.getByRole("button", { name: "Make Grace a team admin" }),
    );

    expect(await screen.findByText("Grace is now a team admin")).toBeDefined();
    expect(sent).toEqual([`admin ${GRACE.id}`]);
    await dialog.findByRole("heading", { name: "Leave Design?" });
    await userEvent.click(
      await dialog.findByRole("button", { name: "Stay in Design" }),
    );
    expect(
      await screen.findByRole("button", { name: "Leave Design" }),
    ).toBeDefined();
  });

  it("stays the only one, and says so, when making somebody else one fails", async () => {
    openPage({ team: { ...DESIGN, is_team_admin: true } });
    server.use(
      http.patch(`${TEAM_PATH}/members/:uid`, () =>
        HttpResponse.json({ detail: "Try again in a minute" }, { status: 503 }),
      ),
    );
    const dialog = await openLeave("Pick the next team admin");
    await userEvent.click(dialog.getByRole("radio", { name: "Grace Kim" }));
    await userEvent.click(
      dialog.getByRole("button", { name: "Make Grace a team admin" }),
    );

    expect(
      await screen.findByText("Couldn't make Grace a team admin"),
    ).toBeDefined();
    const still = within(
      screen.getByRole("dialog", { name: "Who is Design's next team admin?" }),
    );
    expect(
      still.getByRole<HTMLInputElement>("radio", { name: "Grace Kim" }).checked,
    ).toBe(true);
    expect(
      still.getByRole<HTMLButtonElement>("button", {
        name: "Make Grace a team admin",
      }).disabled,
    ).toBe(false);
  });

  it("can still leave when there is another", async () => {
    openPage({
      team: { ...DESIGN, is_team_admin: true },
      members: [
        teamMember(NADIA, { is_admin: true }),
        teamMember(LEE, { is_admin: true }),
      ],
    });

    expect(await openLeave()).toBeDefined();
    expect(
      await screen.findByRole("heading", { name: "Leave Design?" }),
    ).toBeDefined();
  });

  it("adds someone first when nobody else is in the team", async () => {
    signInAs(NICHOLAS);
    openPage({
      team: { ...DESIGN, is_team_admin: true, member_count: 1 },
      members: [teamMember(NICHOLAS, { is_admin: true })],
    });

    expect(
      await screen.findByText(
        "You're the only one in Design, so you can't leave yet. Add someone and make them a team admin first.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^(Leave|Pick)/ })).toBeNull();
  });
});
