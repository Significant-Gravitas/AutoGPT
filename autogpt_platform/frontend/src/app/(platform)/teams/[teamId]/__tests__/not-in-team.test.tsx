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
import TeamPlacePage from "../page";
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

const MEMBERS = [teamMember(LEE), teamMember(NADIA, { is_admin: true })];

/** The page of a team that isn't the reader's. The list knows its workflows,
 *  the team's own answer doesn't. */
function openTeam(team: TeamResponse, members: TeamMemberResponse[] = MEMBERS) {
  const shown = { ...team, id: "team-design", member_count: members.length };
  serveTeam({ team: { ...shown, workflow_count: null }, members });
  server.use(getGetV2ListWorkspacesMockHandler([shown]));
  render(<TeamPlacePage />);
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
    openTeam({ ...SECRET, workflow_count: 4 }, [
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
