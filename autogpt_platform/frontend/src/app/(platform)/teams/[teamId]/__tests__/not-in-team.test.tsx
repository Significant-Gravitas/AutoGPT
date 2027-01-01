import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import {
  getGetV2GetWorkspaceDetailsMockHandler,
  getGetV2ListWorkspacesMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { OPS, SECRET } from "../../__tests__/fixtures";
import { settled } from "../../__tests__/settled";
import TeamPlacePage from "../page";
import { MARIA, QUINN, READS, serveTeamExperts } from "./experts";
import {
  ELENA,
  EVERYONE,
  GRACE,
  LEE,
  NADIA,
  NICHOLAS,
  PRIYA,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
} from "./place";

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useParams: () => ({ teamId: "team-design" }),
    useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
    usePathname: () => "/teams/team-design",
    useSearchParams: () => new URLSearchParams(),
  };
});

const EXPERTS_PATH = "*/api/orgs/:orgId/workspaces/:teamId/experts";
// What the server lets the organization's owner and admins do from outside.
const LOOKS = { ...READS, access: "view" as const, can_stop: true };
const MEMBERS = [teamMember(LEE), teamMember(NADIA, { is_admin: true })];

const listRead = vi.fn();

/** The page of a team that isn't the reader's. */
function openTeam(
  team: TeamResponse,
  members: TeamMemberResponse[] = MEMBERS,
  experts: TeamExpert[] = [],
) {
  const shown = { ...team, id: "team-design", member_count: members.length };
  listRead.mockClear();
  serveTeam({ team: shown, members });
  server.use(
    getGetV2ListWorkspacesMockHandler(({ request }) => {
      listRead(new URL(request.url).search);
      return [{ ...shown, workflow_count: null }];
    }),
  );
  serveTeamExperts({ experts, permissions: LOOKS });
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(<TeamPlacePage />, { queryClient });
  return queryClient;
}

async function menuItems() {
  const menu = within(await screen.findByRole("menu"));
  return menu.getAllByRole("menuitem").map((item) => item.textContent);
}

async function teamBox(name: string) {
  return within(
    await screen.findByRole("region", { name: `Everyone in ${name}` }),
  );
}

beforeEach(() => signInAs(GRACE));

afterEach(signOut);

describe("An open team, before joining", () => {
  it("says what joining gives, and shows who is in it", async () => {
    openTeam(OPS);

    expect(await screen.findByText("You're not in Ops")).toBeDefined();
    expect(
      screen.getByText(
        "Join and this box is yours: your chats and files in Ops, which only you see.",
      ),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Join Ops" })).toBeDefined();
    expect(screen.queryByRole("tab")).toBeNull();

    const box = await teamBox("Ops");
    expect(
      box.getByText("Its 2 members share its workflows and experts"),
    ).toBeDefined();
    expect(await box.findByText("Lee Chen")).toBeDefined();
    expect(box.getByText("Nadia Rahman")).toBeDefined();
    expect(box.queryByRole("button")).toBeNull();
    expect(screen.queryByRole("button", { name: "Team settings" })).toBeNull();
  });

  it("opens for someone who was added meanwhile, and never says both", async () => {
    let reads = 0;
    const shown = { ...OPS, id: "team-design" };
    serveTeam({ members: [...MEMBERS, teamMember(GRACE)] });
    server.use(
      getGetV2ListWorkspacesMockHandler([shown]),
      getGetV2GetWorkspaceDetailsMockHandler(() => ({
        ...shown,
        is_member: reads++ > 0,
      })),
    );
    let saidBoth = false;
    const watcher = new MutationObserver(() => {
      const text = document.body.textContent ?? "";
      saidBoth ||= text.includes("You're not in") && text.includes("(you)");
    });
    watcher.observe(document.body, { childList: true, subtree: true });
    render(<TeamPlacePage />);

    expect(await screen.findByRole("tab", { name: "Chats" })).toBeDefined();
    watcher.disconnect();
    expect(saidBoth).toBe(false);
    expect(screen.queryByText("You're not in Ops")).toBeNull();
  });

  it("can read the team again for someone added meanwhile, when that fails", async () => {
    let reads = 0;
    let isDown = true;
    const shown = { ...OPS, id: "team-design" };
    serveTeam({ members: [...MEMBERS, teamMember(GRACE)] });
    server.use(
      getGetV2ListWorkspacesMockHandler([shown]),
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () => {
        if (reads++ === 0) return HttpResponse.json(shown);
        // Hidden answers aren't asked for again; any other three times more.
        return isDown
          ? HttpResponse.json({ detail: "busy" }, { status: 503 })
          : HttpResponse.json({ ...shown, is_member: true });
      }),
    );
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    render(<TeamPlacePage />);

    await waitFor(() => expect(reads).toBe(2));
    await vi.advanceTimersByTimeAsync(10_000);
    const again = await screen.findByRole("button", { name: "Try again" });
    isDown = false;
    await userEvent.click(again);

    expect(await screen.findByRole("tab", { name: "Chats" })).toBeDefined();
  });

  it("stands again when the team, read again, still doesn't have the person", async () => {
    let reads = 0;
    const shown = { ...OPS, id: "team-design" };
    serveTeam({ members: [...MEMBERS, teamMember(GRACE)] });
    server.use(
      getGetV2ListWorkspacesMockHandler([shown]),
      getGetV2GetWorkspaceDetailsMockHandler(() => {
        reads++;
        return shown;
      }),
    );
    render(<TeamPlacePage />);

    await waitFor(() => expect(reads).toBe(2));
    expect(await screen.findByText("You're not in Ops")).toBeDefined();
    expect(screen.getByRole("button", { name: "Join Ops" })).toBeDefined();
    const box = await teamBox("Ops");
    expect(await box.findByText("Lee Chen")).toBeDefined();
    expect(box.queryByText(/\(you\)/)).toBeNull();
  });

  it("lets an admin look after it too", async () => {
    signInAs(ELENA);
    openTeam(OPS);

    const box = await teamBox("Ops");
    expect(
      await box.findByRole("button", { name: "Add people" }),
    ).toBeDefined();
    expect(box.getByText("Members of Ops")).toBeDefined();
    expect(screen.getByRole("button", { name: "Team settings" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Join Ops" })).toBeDefined();
  });
});

describe("A private team, looked into", () => {
  it.each([
    ["the owner", NICHOLAS, "As Acme's owner"],
    ["an admin", ELENA, "As an admin of Acme"],
  ])("tells %s why, and whom to ask", async (_who, person, role) => {
    signInAs(person);
    const queryClient = openTeam({ ...SECRET, workflow_count: 4 }, [
      teamMember(NADIA, { is_admin: true }),
      teamMember(PRIYA, { is_admin: true }),
      teamMember(LEE),
    ]);

    expect(
      await screen.findByText(
        `You're not a member of Secret. ${role} you can see who is in it, add or remove people and change the team. Nobody's chats are shown to you. To join, ask Nadia or Priya to add you.`,
      ),
    ).toBeDefined();
    for (const part of ["Private team", "3 members", "4 workflows"]) {
      expect(await screen.findByText(part)).toBeDefined();
    }
    const box = await teamBox("Secret");
    expect(box.getByText("3 members share 4 workflows")).toBeDefined();
    expect(screen.queryByRole("button", { name: /Join/ })).toBeNull();
    expect(screen.queryByRole("tab")).toBeNull();

    // All teams with their workflows are a slow read, and the team says its own.
    await settled(queryClient);
    expect(listRead).not.toHaveBeenCalledWith("?detail=full");
  });

  it("adds people and opens a person from there", async () => {
    signInAs(ELENA);
    openTeam(SECRET);

    const box = await teamBox("Secret");
    await userEvent.click(await box.findByRole("button", { name: /Lee Chen/ }));
    const panel = within(await screen.findByRole("dialog"));
    expect(
      panel.getByRole("button", { name: "Remove Lee from Secret" }),
    ).toBeDefined();
    await userEvent.keyboard("{Escape}");

    await userEvent.click(box.getByRole("button", { name: "Add people" }));
    expect(
      await screen.findByRole("dialog", { name: "Add people to Secret" }),
    ).toBeDefined();
  });

  it("doesn't count the reader among those who are in it already", async () => {
    signInAs(ELENA);
    openTeam(
      SECRET,
      EVERYONE.filter((person) => person !== ELENA).map((person) =>
        teamMember(person),
      ),
    );

    const box = await teamBox("Secret");
    await userEvent.click(
      await box.findByRole("button", { name: "Add people" }),
    );
    expect(
      await screen.findByText("Everyone else at Acme is already in Secret."),
    ).toBeDefined();
  });

  it("says when its members can't be loaded", async () => {
    signInAs(ELENA);
    openTeam(SECRET);
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId/members", () =>
        HttpResponse.json({ detail: "no" }, { status: 400 }),
      ),
    );

    expect(
      await screen.findByText("We couldn't load Secret's members."),
    ).toBeDefined();
  });
});

describe("The experts of a team, from outside it", () => {
  it.each([
    [
      "a private team",
      SECRET,
      "You're not in Secret, so you can pause or fire its experts and nothing more. To create or hire one, ask Nadia to add you.",
    ],
    [
      "an open team",
      OPS,
      "You're not in Ops, so you can pause or fire its experts and nothing more. To create or hire one, join Ops.",
    ],
  ])("lets an admin pause and fire those of %s", async (_what, team, line) => {
    signInAs(ELENA);
    openTeam(team, MEMBERS, [MARIA, QUINN]);

    const experts = within(
      await screen.findByRole("region", { name: `${team.name}'s experts` }),
    );
    expect(experts.getByText("2")).toBeDefined();
    expect(await experts.findByText(line)).toBeDefined();
    expect(experts.queryByRole("link")).toBeNull();

    await userEvent.click(
      experts.getByRole("button", { name: "Maria actions" }),
    );
    expect(await menuItems()).toEqual(["Pause", "Fire Maria"]);
    await userEvent.click(screen.getByRole("menuitem", { name: "Fire Maria" }));
    expect(
      await screen.findByRole("dialog", { name: "Fire Maria?" }),
    ).toBeDefined();
  });

  it("only lets them fire one that is paused", async () => {
    signInAs(NICHOLAS);
    openTeam(SECRET, MEMBERS, [QUINN]);

    const row = within(await screen.findByRole("listitem", { name: "Quinn" }));
    expect(row.getByText(/Paused$/)).toBeDefined();
    await userEvent.click(row.getByRole("button", { name: "Quinn actions" }));
    expect(await menuItems()).toEqual(["Fire Quinn"]);
  });

  it("aren't shown to a member, who can do nothing with them", async () => {
    const asked = vi.fn();
    const queryClient = openTeam(OPS, MEMBERS, [MARIA]);
    server.use(
      http.get(EXPERTS_PATH, () => {
        asked();
        return HttpResponse.json({ experts: [MARIA], permissions: LOOKS });
      }),
    );
    expect(await screen.findByText("You're not in Ops")).toBeDefined();
    await settled(queryClient);

    expect(asked).not.toHaveBeenCalled();
    expect(screen.queryByRole("region", { name: "Ops's experts" })).toBeNull();
  });

  it("aren't shown to an admin whom the server lets do nothing with them", async () => {
    signInAs(ELENA);
    const asked = vi.fn();
    const queryClient = openTeam(SECRET);
    server.use(
      http.get(EXPERTS_PATH, () => {
        asked();
        return HttpResponse.json({
          experts: [MARIA],
          permissions: { ...LOOKS, can_stop: false },
        });
      }),
    );
    await waitFor(() => expect(asked).toHaveBeenCalled());
    await settled(queryClient);

    expect(
      screen.queryByRole("region", { name: "Secret's experts" }),
    ).toBeNull();
  });

  it("can be asked for again when they can't be read", async () => {
    signInAs(ELENA);
    let isDown = true;
    openTeam(SECRET);
    server.use(
      http.get(EXPERTS_PATH, () =>
        isDown
          ? HttpResponse.json({ detail: "no" }, { status: 400 })
          : HttpResponse.json({ experts: [MARIA], permissions: LOOKS }),
      ),
    );
    // The list asks again by itself first.
    vi.useFakeTimers({ shouldAdvanceTime: true });
    onTestFinished(() => void vi.useRealTimers());
    await vi.advanceTimersByTimeAsync(10_000);
    expect(
      await screen.findByText("Couldn't load Secret's experts."),
    ).toBeDefined();

    isDown = false;
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("region", { name: "Secret's experts" }),
    ).toBeDefined();
  });
});
