import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SESSION_LIST_REFETCH_INTERVAL_MS } from "@/app/(platform)/copilot/useSessionList";
import { getGetV2GetOrganizationPlanStatusMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { getLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { server } from "@/mocks/mock-server";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL, ORG_ID, SECRET } from "../../__tests__/fixtures";
import { renderPage } from "../../__tests__/render-page";
import TeamPlacePage from "../page";
import {
  ELENA,
  GRACE,
  NADIA,
  NICHOLAS,
  PRIYA,
  chat,
  expert,
  file,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
  workflow,
} from "./place";

const NOW = new Date("2026-12-23T15:00:00Z");
const HOUR = 3_600_000;
const LONG_NAME = "International Partnerships and Alliances";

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

function hoursAgo(hours: number) {
  return new Date(NOW.getTime() - hours * HOUR).toISOString();
}

function chats(count: number) {
  return Array.from({ length: count }, (_, index) =>
    chat({
      id: `chat-${index}`,
      title: `Chat ${index}`,
      updated_at: hoursAgo(index + 1),
    }),
  );
}

async function openBox(name: string) {
  return within(await screen.findByRole("region", { name }));
}

beforeEach(() => {
  vi.useFakeTimers({ now: NOW, toFake: ["Date"] });
  route.push.mockClear();
  signInAs(NICHOLAS);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
  signOut();
});

describe("Only you", () => {
  it("lists the person's chats with whom and when, and their files", async () => {
    serveTeam({
      experts: [expert("Alex")],
      chats: [
        chat({ id: "a", title: "Launch page copy", updated_at: hoursAgo(2) }),
        chat({
          id: "b",
          title: null,
          updated_at: hoursAgo(26),
          expert_id: "expert-alex",
        }),
        chat({ id: "c", title: "Old posts", is_processing: true }),
        chat({ id: "d", title: "With others", is_multiplayer: true }),
      ],
      files: [file("logo.png"), file("notes.txt"), file("agent.json")],
    });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(box.getByText("Your chats and files in Design")).toBeDefined();
    const first = await box.findByRole("link", { name: /^Launch page copy/ });
    expect(within(first).getByText("Otto")).toBeDefined();
    expect(within(first).getByText("2h")).toBeDefined();
    expect(first.getAttribute("href")).toContain("sessionId=a");
    const second = box.getByRole("link", { name: /^Untitled chat/ });
    expect(await within(second).findByText("Alex")).toBeDefined();
    expect(within(second).getByText("1d")).toBeDefined();
    expect(
      within(box.getByRole("link", { name: /^Old posts/ })).getByText(
        "Working",
      ),
    ).toBeDefined();
    expect(box.queryByText("With others")).toBeNull();
    const files = box.getByRole("link", { name: /^Your files here/ });
    expect(within(files).getByText("2")).toBeDefined();
    expect(files.getAttribute("href")).toBe("/artifacts?teamId=team-design");
  });

  it("asks for the latest chats, pinned or not, and again while one works", async () => {
    vi.useFakeTimers({ now: NOW, shouldAdvanceTime: true });
    const asked: URLSearchParams[] = [];
    let isWorking = true;
    serveTeam();
    server.use(
      http.get("/api/proxy/api/chat/sessions", ({ request }) => {
        asked.push(new URL(request.url).searchParams);
        return HttpResponse.json({
          sessions: [chat({ id: "a", title: "Q1", is_processing: isWorking })],
          total: 1,
        });
      }),
    );
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(await box.findByText("Working")).toBeDefined();
    expect(asked[0].get("pinned_first")).toBe("false");

    isWorking = false;
    act(() => {
      vi.advanceTimersByTime(SESSION_LIST_REFETCH_INTERVAL_MS);
    });
    await waitFor(() => expect(box.queryByText("Working")).toBeNull());

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3 * SESSION_LIST_REFETCH_INTERVAL_MS);
    });
    expect(asked).toHaveLength(2);
  });

  it("links to the files even when the newest ones are all hidden", async () => {
    serveTeam({ files: [file("agent.json")], hasMoreFiles: true });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(
      (await box.findByRole("link", { name: /^Your files here/ })).textContent,
    ).toBe("Your files here");
    expect(box.queryByText(/Nothing here yet/)).toBeNull();
  });

  it("says the person's experts couldn't be read, and reads them again", async () => {
    let failures = 1;
    serveTeam({ experts: [expert("Alex")] });
    server.use(
      http.get("/api/proxy/api/experts", () => {
        if (failures-- > 0) {
          return HttpResponse.json({ detail: "no" }, { status: 500 });
        }
      }),
    );
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(
      await box.findByText("We couldn't load your experts in Design."),
    ).toBeDefined();
    expect(box.getByRole("button", { name: "Otto" })).toBeDefined();
    await userEvent.click(box.getByRole("button", { name: "Try again" }));

    expect(await box.findByText("Alex")).toBeDefined();
  });

  it("shows four chats, and the rest when asked", async () => {
    serveTeam({ chats: chats(23) });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    const all = await box.findByRole("button", {
      name: "All 23 of your chats here",
    });
    expect(box.getAllByRole("link")).toHaveLength(4);

    await userEvent.click(all);

    expect(box.getAllByRole("link")).toHaveLength(23);
    expect(
      box.queryByRole("button", { name: /of your chats here/ }),
    ).toBeNull();
    expect(box.queryByText(/your most recent chats/)).toBeNull();
  });

  it("says where the chats are that one answer doesn't hold", async () => {
    serveTeam({ chats: chats(5), chatTotal: 140 });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    await userEvent.click(
      await box.findByRole("button", { name: "All 140 of your chats here" }),
    );

    expect(box.getByText(/your most recent chats/)).toBeDefined();
  });

  it("doesn't say there is nothing while the server has older chats", async () => {
    serveTeam({
      chats: [chat({ id: "s", title: "With others", is_multiplayer: true })],
      chatTotal: 140,
    });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(await box.findByText(/your most recent chats/)).toBeDefined();
    expect(box.queryByText(/Nothing here yet/)).toBeNull();
  });

  it("is empty for a new member, with somebody to start a chat with", async () => {
    signInAs(GRACE);
    serveTeam();
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(
      await box.findByText(
        "Nothing here yet. Start a chat and it shows up in this box.",
      ),
    ).toBeDefined();
    expect(box.getByRole("button", { name: "Otto" })).toBeDefined();
    expect(box.queryByText("Your files here")).toBeNull();
  });

  it("starts a chat in the team, with Otto or one of the person's own experts", async () => {
    serveTeam({ experts: [expert("Alex")] });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(getLastUsedTeam(ORG_ID)).toBeNull();

    await userEvent.click(await box.findByRole("button", { name: "Alex" }));
    expect(route.push).toHaveBeenLastCalledWith(
      "/home?expertId=expert-alex&new=1",
    );
    expect(getLastUsedTeam(ORG_ID)).toBe(DESIGN.id);

    await userEvent.click(box.getByRole("button", { name: "Otto" }));
    expect(route.push).toHaveBeenLastCalledWith("/home");
  });

  it("offers no expert whose chats are kept in another team", async () => {
    serveTeam({
      experts: [expert("Alex")],
      expertsTeamID: null,
      chats: [chat({ id: "a", title: "Old one", expert_id: "expert-alex" })],
    });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    const row = await box.findByRole("link", { name: /^Old one/ });
    expect(await within(row).findByText("Alex")).toBeDefined();
    expect(box.getByRole("button", { name: "Otto" })).toBeDefined();
    expect(box.queryByRole("button", { name: "Alex" })).toBeNull();
  });

  it("keeps the experts there is no room for behind a button", async () => {
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(300);
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
      new DOMRect(0, 0, 100, 40),
    );
    serveTeam({ experts: ["Alex", "Frankie", "Casey"].map(expert) });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    const more = await box.findByRole("button", { name: "More experts" });
    expect(box.getByRole("button", { name: "Alex" })).toBeDefined();
    expect(box.queryByRole("button", { name: "Frankie" })).toBeNull();

    await userEvent.click(more);
    const list = within(
      await screen.findByRole("dialog", { name: "Start a chat with" }),
    );
    expect(list.getByText("Your own experts")).toBeDefined();
    expect(list.queryByText(/Hire for/)).toBeNull();

    await userEvent.click(
      list.getByRole("button", { name: "Casey Casey's job" }),
    );
    expect(route.push).toHaveBeenLastCalledWith(
      "/home?expertId=expert-casey&new=1",
    );
  });

  it("starts nothing while the organization's plan is over, and says why", async () => {
    serveTeam({
      experts: [expert("Alex")],
      chats: [chat({ id: "a", title: "Launch page copy" })],
    });
    server.use(
      getGetPlatformConfigMockHandler({ payment_enabled: true }),
      getGetV2GetOrganizationPlanStatusMockHandler({
        state: "ended",
        ends_at: new Date("2026-12-21T00:00:00Z"),
        full_access_until: new Date("2026-12-21T00:00:00Z"),
        org_id: ORG_ID,
        org_name: "Acme",
        owner_name: "Nicholas",
        can_renew: true,
      }),
    );
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(
      await box.findByText(
        "Acme's plan ended on Dec 20. Workflows and chats are read-only until it's renewed.",
      ),
    ).toBeDefined();
    expect(
      box.getByRole<HTMLButtonElement>("button", { name: "Otto" }).disabled,
    ).toBe(true);
    expect(
      await box.findByRole("link", { name: /^Launch page copy/ }),
    ).toBeDefined();
  });

  it("says the chats couldn't be read, and reads them again", async () => {
    let failures = 1;
    serveTeam({ files: [file("logo.png")] });
    server.use(
      http.get("/api/proxy/api/chat/sessions", () =>
        failures-- > 0
          ? HttpResponse.json({ detail: "no" }, { status: 500 })
          : HttpResponse.json({
              sessions: [chat({ id: "a", title: "Launch page copy" })],
              total: 1,
            }),
      ),
    );
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(
      await box.findByText("We couldn't load your chats in Design."),
    ).toBeDefined();
    expect(box.queryByText(/Nothing here yet/)).toBeNull();

    await userEvent.click(box.getByRole("button", { name: "Try again" }));

    expect(
      await box.findByRole("link", { name: /^Launch page copy/ }),
    ).toBeDefined();
  });

  it("says the files couldn't be read, and reads them again", async () => {
    let failures = 1;
    serveTeam();
    server.use(
      http.get("/api/proxy/api/workspace/files", () =>
        failures-- > 0
          ? HttpResponse.json({ detail: "no" }, { status: 500 })
          : HttpResponse.json({ files: [file("logo.png")], has_more: true }),
      ),
    );
    renderPage(<TeamPlacePage />);

    const box = await openBox("Only you");
    expect(
      await box.findByText("We couldn't load your files in Design."),
    ).toBeDefined();
    expect(box.queryByText(/Nothing here yet/)).toBeNull();

    await userEvent.click(box.getByRole("button", { name: "Try again" }));

    const files = await box.findByRole("link", { name: /^Your files here/ });
    expect(within(files).getByText("1+")).toBeDefined();
  });

  it("leaves a long team name out of its sentence", async () => {
    serveTeam({ team: { ...DESIGN, name: LONG_NAME } });
    renderPage(<TeamPlacePage />);

    expect(
      await screen.findByRole("heading", { level: 1, name: LONG_NAME }),
    ).toBeDefined();
    const box = await openBox("Only you");
    expect(box.getByText("Your chats and files here")).toBeDefined();
    expect(
      screen.getByRole("region", { name: "Everyone in this team" }),
    ).toBeDefined();
  });
});

describe("Everyone in the team", () => {
  const WORKFLOWS = [
    workflow({
      id: "w1",
      name: "Launch page checker",
      last_run_at: new Date(hoursAgo(23)),
    }),
    workflow({
      id: "w2",
      name: "Brand audit",
      creator_name: "Aisha Bello",
      last_run_at: new Date(hoursAgo(51)),
    }),
    workflow({ id: "w3", name: "Never ran", creator_name: "Unknown" }),
    workflow({ id: "w4", name: "The fourth" }),
  ];

  it("lists three workflows and opens the tab with all of them", async () => {
    serveTeam({ workflows: WORKFLOWS, workflowTotal: 7 });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Everyone in Design");
    expect(await box.findByText("Nadia Rahman · ran yesterday")).toBeDefined();
    expect(box.getByText("Aisha Bello · ran Mon")).toBeDefined();
    expect(box.getByText("Never ran")).toBeDefined();
    expect(box.queryByText(/Unknown/)).toBeNull();
    expect(box.queryByText("The fourth")).toBeNull();

    await userEvent.click(box.getByRole("button", { name: "All 7 workflows" }));

    expect(
      screen.getByRole("tab", { name: "Workflows", selected: true }),
    ).toBeDefined();
    expect(
      await screen.findByText("Everyone in Design can use these."),
    ).toBeDefined();
    expect(await screen.findByText("The fourth")).toBeDefined();
  });

  it("still makes a workflow when the list can't be read", async () => {
    serveTeam();
    server.use(
      http.get("/api/proxy/api/library/agents", () =>
        HttpResponse.json({ detail: "no" }, { status: 500 }),
      ),
    );
    renderPage(<TeamPlacePage />);
    await screen.findByText("We couldn't load Design's workflows.");

    await userEvent.click(screen.getByRole("tab", { name: "Workflows" }));
    await userEvent.click(
      await screen.findByRole("button", { name: "New workflow" }),
    );

    expect(route.push).toHaveBeenCalledWith("/build");
  });

  it("offers a first workflow, which goes to the team", async () => {
    serveTeam({
      team: { ...DESIGN, member_count: 1, is_team_admin: true },
      members: [teamMember(NICHOLAS, { is_admin: true })],
    });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Everyone in Design");
    expect(await box.findByText("No workflows yet")).toBeDefined();
    expect(box.getByText("1 member. You're its team admin.")).toBeDefined();
    expect(await box.findByText("Team admin: you")).toBeDefined();

    await userEvent.click(box.getByRole("button", { name: "New workflow" }));

    expect(route.push).toHaveBeenCalledWith("/build");
    expect(getLastUsedTeam(ORG_ID)).toBe(DESIGN.id);
  });

  it.each([
    ["the owner", NICHOLAS, {}, "Team admin: Nadia"],
    ["an admin of the organization", ELENA, {}, "Team admin: Nadia"],
    ["its team admin", NADIA, { is_team_admin: true }, "Team admin: you"],
  ])("lets %s change the team", async (_who, person, fields, admins) => {
    signInAs(person);
    serveTeam({ team: { ...DESIGN, ...fields } });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Everyone in Design");
    expect(
      await screen.findByRole("button", { name: "Team settings" }),
    ).toBeDefined();
    expect(await box.findByText(admins)).toBeDefined();
    expect(box.queryByText(/to add someone/)).toBeNull();
  });

  it.each([
    ["a member", GRACE],
    ["a billing manager", PRIYA],
  ])("tells %s whom to ask", async (_who, person) => {
    signInAs(person);
    serveTeam();
    const queryClient = new QueryClient();
    renderPage(<TeamPlacePage />, { queryClient });

    const box = await openBox("Everyone in Design");
    expect(
      await box.findByText("Team admin: Nadia. Ask Nadia to add someone."),
    ).toBeDefined();
    // Until the organization's roles are read, nobody may change anything.
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    expect(screen.queryByRole("button", { name: "Team settings" })).toBeNull();
  });

  it("counts the people behind five initials, and opens Members", async () => {
    serveTeam({
      team: { ...DESIGN, member_count: 8 },
      members: Array.from({ length: 8 }, (_, index) =>
        teamMember(
          { id: `p${index}`, name: `Person ${index}`, email: "p@acme.test" },
          { is_admin: index < 3 },
        ),
      ),
    });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Everyone in Design");
    const row = await box.findByRole("button", { name: "8 members" });
    expect(box.getByText("+3")).toBeDefined();
    expect(box.getByText("Team admins: Person and 2 others")).toBeDefined();

    await userEvent.click(row);

    expect(
      screen.getByRole("tab", { name: "Members", selected: true }),
    ).toBeDefined();
  });

  it("marks a private team, and nothing else about who sees it", async () => {
    serveTeam({ team: { ...SECRET, id: DESIGN.id, is_member: true } });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Everyone in Secret");
    expect(box.getByText("Private")).toBeDefined();
    expect(screen.queryByText(/can also see|can see who/)).toBeNull();
  });

  it("is everyone's in General", async () => {
    serveTeam({
      team: { ...GENERAL, id: DESIGN.id },
      members: [teamMember(NICHOLAS, { is_admin: true })],
    });
    renderPage(<TeamPlacePage />);

    const box = await openBox("Everyone in General");
    expect(box.getByText("All 12 members of Acme share these")).toBeDefined();
    expect(await box.findByText("They come and go with Acme")).toBeDefined();
    expect(screen.getByText("The team everyone at Acme is in")).toBeDefined();
  });

  it("says each list that couldn't be read, and reads it again", async () => {
    serveTeam({ workflows: WORKFLOWS });
    let failures = 2;
    server.use(
      http.get("/api/proxy/api/library/agents", () => {
        if (failures-- > 0) {
          return HttpResponse.json({ detail: "no" }, { status: 500 });
        }
      }),
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId/members", () => {
        if (failures-- > 0) {
          return HttpResponse.json({ detail: "no" }, { status: 500 });
        }
      }),
    );
    renderPage(<TeamPlacePage />);

    const box = await openBox("Everyone in Design");
    expect(
      await box.findByText("We couldn't load Design's workflows."),
    ).toBeDefined();
    expect(
      await box.findByText("We couldn't load Design's members."),
    ).toBeDefined();

    for (const retry of box.getAllByRole("button", { name: "Try again" })) {
      await userEvent.click(retry);
    }

    expect(await box.findByText("Launch page checker")).toBeDefined();
    expect(await box.findByText("Team admin: Nadia")).toBeDefined();
  });
});
