import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV2ListGrantsSharedWithMyTeamsQueryKey } from "@/app/api/__generated__/endpoints/grants/grants";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { server } from "@/mocks/mock-server";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL, ORG_ID } from "../../__tests__/fixtures";
import { renderPage } from "../../__tests__/render-page";
import { TeamWorkflowsTab } from "../components/TeamWorkflowsTab/TeamWorkflowsTab";
import TeamPlacePage from "../page";
import { GRACE, serveTeam, signInAs, signOut, workflow } from "./place";

const RECEIVED_URL = `/api/proxy/api/orgs/${ORG_ID}/grants/received`;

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

function shared(
  name: string,
  fields: Partial<ReceivedGrantResponse> = {},
): ReceivedGrantResponse {
  return {
    id: `grant-${name}`,
    agent_graph_id: `graph-${name}`,
    agent_graph_version: 2,
    follow_latest: true,
    principal_id: DESIGN.id,
    capability: "EXECUTE",
    credential_mode: "CONSUMER",
    graph_name: name,
    graph_description: null,
    created_at: new Date(2026, 11, 18, 9),
    shared_by_name: "Nicholas",
    from_team_id: "team-platform",
    from_team_name: "Platform",
    has_external_trigger: false,
    ...fields,
  };
}

function answerReceived(...grants: ReceivedGrantResponse[]) {
  server.use(http.get(RECEIVED_URL, () => HttpResponse.json(grants)));
}

/** Answers once the test, or its end, lets go. */
let letGo = () => {};
let isReceivedAsked = false;
function holdReceived(...grants: ReceivedGrantResponse[]) {
  const held = new Promise<void>((resolve) => (letGo = resolve));
  server.use(
    http.get(RECEIVED_URL, async () => {
      isReceivedAsked = true;
      await held;
      return HttpResponse.json(grants);
    }),
  );
}

/** Moves the page's clock, and lets what is under way get on. */
function pass(ms: number) {
  return act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
    await new Promise((resolve) => setImmediate(resolve));
  });
}

/** For a clock that stands still: waits a millisecond of it at a time, and
 *  a quarter of a second at most, so the page's own second can't run out
 *  meanwhile. */
async function until(isTrue: () => unknown) {
  for (let ms = 0; ms < 250 && !isTrue(); ms++) await pass(1);
  expect(isTrue()).toBeTruthy();
}

const noRetries = () =>
  new QueryClient({ defaultOptions: { queries: { retry: false } } });

/** Once the server has answered for what was shared with the person's teams. */
const sharesAre = (status: "success" | "error", queryClient: QueryClient) =>
  waitFor(() =>
    expect(
      queryClient.getQueryState(
        getGetV2ListGrantsSharedWithMyTeamsQueryKey(ORG_ID),
      )?.status,
    ).toBe(status),
  );

async function openWorkflows(
  name = "Made in Design",
  queryClient?: QueryClient,
) {
  renderPage(<TeamPlacePage />, { queryClient });
  await userEvent.click(await screen.findByRole("tab", { name: "Workflows" }));
  return screen.findByRole("region", { name });
}

function sharedSection() {
  return screen.findByRole("region", { name: "Shared with Design" });
}

/** The grey line at the foot of each row. */
const lines = (section: HTMLElement) =>
  within(section)
    .getAllByRole("listitem")
    .map((row) => [...row.querySelectorAll("p")].at(-1)?.textContent);

beforeEach(() => {
  vi.useFakeTimers({
    now: new Date(2026, 11, 23, 15),
    toFake: ["Date"],
  });
  signInAs(GRACE);
  serveTeam({
    workflows: [workflow({ id: "w1", name: "Launch page checker" })],
    workflowTotal: 7,
  });
});

afterEach(() => {
  letGo();
  isReceivedAsked = false;
  vi.useRealTimers();
  signOut();
});

describe("a team's Workflows tab", () => {
  it("says whose each shared workflow is, who shared it and since when", async () => {
    answerReceived(
      shared("Release notes draft", {
        created_at: new Date(2026, 11, 23, 9),
      }),
      shared("Weekly pipeline summary", {
        capability: "VIEW",
        shared_by_name: "Elena Petrova",
        from_team_id: "team-sales",
        from_team_name: "Sales",
      }),
      shared("From somebody who left", { shared_by_name: null }),
      shared("Lead enrichment", { has_external_trigger: true }),
    );
    await openWorkflows();

    const section = await sharedSection();
    expect(section.textContent).toContain("Shared with Design4");
    expect(lines(section)).toEqual([
      "From Platform · Nicholas shared it today",
      "From Sales · Elena shared it Dec 18 · view only",
      "From Platform · shared Dec 18",
      "From Platform · Nicholas shared it Dec 18 · starts by itself",
    ]);
    const runs = within(section).getAllByRole("link", { name: /^Run / });
    expect(runs.map((run) => run.getAttribute("aria-label"))).toEqual([
      "Run Release notes draft",
      "Run From somebody who left",
    ]);
    expect(runs[0].getAttribute("href")).toContain(`teamId=${DESIGN.id}`);
  });

  it("names no team, and shows no square, where the server leaves it out", async () => {
    answerReceived(
      shared("From a team they can't see", {
        from_team_id: null,
        from_team_name: null,
      }),
      shared("From nobody it names", {
        from_team_id: null,
        from_team_name: null,
        shared_by_name: null,
      }),
    );
    await openWorkflows();

    const section = await sharedSection();
    expect(lines(section)).toEqual([
      "Nicholas shared it Dec 18",
      "Shared Dec 18",
    ]);
    expect(section.querySelector('[data-slot="team-tile"]')).toBeNull();
  });

  it("lists this team's alone, also from another team the person is in", async () => {
    answerReceived(
      shared("From General", {
        from_team_id: GENERAL.id,
        from_team_name: GENERAL.name,
      }),
      shared("For General", { principal_id: GENERAL.id }),
    );
    await openWorkflows();

    const section = await sharedSection();
    expect(within(section).getAllByRole("listitem")).toHaveLength(1);
    expect(within(section).getByText("From General")).toBeDefined();
    expect(screen.queryByText("For General")).toBeNull();
  });

  it("counts what was made in the team, and leaves out an empty shared list", async () => {
    answerReceived(shared("For General", { principal_id: GENERAL.id }));
    const queryClient = noRetries();
    const made = await openWorkflows("Made in Design", queryClient);
    await sharesAre("success", queryClient);

    expect(await within(made).findByText("Launch page checker")).toBeDefined();
    expect(made.textContent).toContain("Made in Design7");
    expect(
      within(made).getByText("Everyone in Design can use these."),
    ).toBeDefined();
    expect(
      within(made).getByRole("button", { name: "New workflow" }),
    ).toBeDefined();
    expect(screen.queryByText(/^Shared with/)).toBeNull();
  });

  describe("while what was shared is on its way", () => {
    beforeEach(async () => {
      holdReceived(shared("Release notes draft"));
      const queryClient = noRetries();
      vi.useFakeTimers({
        now: new Date(2026, 11, 23, 15),
        toFake: ["Date", "setTimeout", "clearTimeout"],
      });
      // The tab alone: the page keeps the open one in its address, which
      // needs a clock that runs.
      render(
        <TeamWorkflowsTab
          orgID={ORG_ID}
          teamID={DESIGN.id}
          teamName={DESIGN.name}
        />,
        { queryClient },
      );
      // Everything but the request held back has its answer.
      await until(() => isReceivedAsked && queryClient.isFetching() === 1);
    });

    it("shows the team's own workflows once it knows what goes above them", async () => {
      expect(
        screen.getByRole("heading", { name: "Made in Design" }),
      ).toBeDefined();
      expect(
        screen.getByRole("button", { name: "New workflow" }),
      ).toBeDefined();
      expect(screen.queryByText("Launch page checker")).toBeNull();

      letGo();
      await until(() => screen.queryByText("Launch page checker"));
      expect(screen.getByText("Release notes draft")).toBeDefined();
    });

    it("shows them after a second when that takes longer", async () => {
      expect(screen.queryByText("Launch page checker")).toBeNull();

      await pass(1000);
      expect(screen.getByText("Launch page checker")).toBeDefined();
      expect(screen.queryByText("Release notes draft")).toBeNull();

      letGo();
      await until(() => screen.queryByText("Release notes draft"));
      expect(screen.getByText("Launch page checker")).toBeDefined();
    });
  });

  it("leaves out a share that opens nothing any more", async () => {
    answerReceived(
      shared("Release notes draft"),
      shared("gone", { graph_name: null, from_team_name: null }),
    );
    await openWorkflows();

    const section = await sharedSection();
    expect(section.textContent).toContain("Shared with Design1");
    expect(within(section).getAllByRole("listitem")).toHaveLength(1);
  });

  it("says this team where its name is too long for a sentence", async () => {
    serveTeam({
      team: { ...DESIGN, name: "International Partnerships and Alliances" },
    });
    answerReceived(shared("Release notes draft"));
    server.use(
      http.get("/api/proxy/api/library/agents", () =>
        HttpResponse.json({ detail: "no" }, { status: 500 }),
      ),
    );
    await openWorkflows("Made in this team");

    expect(
      await screen.findByText("We couldn't load this team's workflows."),
    ).toBeDefined();
    expect(
      await screen.findByRole("region", { name: "Shared with this team" }),
    ).toBeDefined();
  });

  it("shows what was shared with a team that made nothing itself", async () => {
    serveTeam();
    answerReceived(shared("Release notes draft"));
    const made = await openWorkflows();

    expect(await within(made).findByText("No workflows yet")).toBeDefined();
    expect(made.textContent).not.toMatch(/Made in Design\d/);
    expect(
      within(await sharedSection()).getByText("Release notes draft"),
    ).toBeDefined();
  });

  it("says when the shared list couldn't load, and tries again", async () => {
    server.use(
      http.get(RECEIVED_URL, () => HttpResponse.json({}, { status: 500 })),
    );
    await openWorkflows();

    const section = await sharedSection();
    expect(within(section).getByRole("alert").textContent).toBe(
      "We couldn't load what was shared with Design.",
    );
    expect(await screen.findByText("Launch page checker")).toBeDefined();

    holdReceived(shared("Release notes draft"));
    await userEvent.click(
      within(section).getByRole("button", { name: "Try again" }),
    );
    // Asking again takes nothing off the page.
    await waitFor(() =>
      expect(
        within(section).getByRole("button", { name: "Try again" }),
      ).toHaveProperty("disabled", true),
    );
    expect(within(section).getByRole("alert")).toBeDefined();
    expect(screen.getByText("Launch page checker")).toBeDefined();
    letGo();
    expect(
      await within(section).findByText("Release notes draft"),
    ).toBeDefined();
  });

  it("shows no shared list to somebody the server refuses", async () => {
    let asked = 0;
    server.use(
      http.get(RECEIVED_URL, () => {
        asked++;
        return HttpResponse.json({}, { status: 403 });
      }),
    );
    const queryClient = noRetries();
    const made = await openWorkflows("Made in Design", queryClient);
    await sharesAre("error", queryClient);

    expect(await within(made).findByText("Launch page checker")).toBeDefined();
    expect(screen.queryByText(/^Shared with/)).toBeNull();
    expect(screen.queryByText(/couldn't load/)).toBeNull();
    expect(asked).toBe(1);
  });
});
