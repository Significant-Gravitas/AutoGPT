import { getListTeamExpertConnectionsMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import TeamExpertPage from "../page";
import {
  EXPERT_URL,
  MANAGER,
  MEMBER,
  serveExpert,
  serveTeam,
} from "./fixtures";

const ROUTINES_URL = `${EXPERT_URL}/routines`;

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), prefetch: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/teams/design/experts/maria",
  useParams: () => ({ teamId: "design", expertId: "maria" }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-lee" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

function routine(
  title: string,
  over: Partial<TeamExpertRoutine> = {},
): TeamExpertRoutine {
  return {
    id: title,
    expert_id: "maria",
    created_at: new Date("2026-12-01T00:00:00Z"),
    title,
    prompt: `Do the ${title.toLowerCase()}.`,
    crons: ["0 9 * * 1-5"],
    timezone: "Europe/London",
    run_at: null,
    asks: [],
    from_roster: false,
    enabled: true,
    responsible_user_id: "user-lee",
    connection_ids: [],
    stopped_by: null,
    version: "v1",
    ...over,
  };
}

let routines: TeamExpertRoutine[];
let runs: object[];

function renderPage(search = "?tab=routines") {
  render(
    <NuqsTestingAdapter searchParams={search} hasMemory>
      <TeamExpertPage />
    </NuqsTestingAdapter>,
  );
}

beforeEach(() => {
  openCompany();
  routines = [];
  runs = [];
  serveExpert();
  serveTeam();
  server.use(
    http.get(`${EXPERT_URL}/runs`, () =>
      HttpResponse.json({ runs, has_more: false, next_before: null }),
    ),
    getListTeamExpertConnectionsMockHandler({
      connections: [
        {
          id: "c1",
          title: "Design wiki",
          provider: "notion",
          type: "oauth2",
          service: "notion",
          service_name: "Notion",
          service_icon: null,
          owner: "team",
        },
      ],
      permissions: MANAGER,
    }),
    http.get(ROUTINES_URL, () =>
      HttpResponse.json({ routines, permissions: MANAGER }),
    ),
  );
});

afterEach(leaveCompany);

async function findRows() {
  const tab = await screen.findByRole("region", { name: "Routines" });
  return (await within(tab).findAllByRole("button")).map(
    (row) => row.textContent,
  );
}

describe("The Routines tab of a team's expert", () => {
  it("says when each runs, who is responsible, and whether it is on", async () => {
    routines = [
      routine("Posts check"),
      routine("Links check", { responsible_user_id: "nadia" }),
      routine("Report", { enabled: false, responsible_user_id: null }),
      routine("Digest", {
        enabled: false,
        responsible_user_id: null,
        crons: ["H 9 * * 1"],
        asks: ["Which pages matter?"],
      }),
      routine("Orphan", {
        responsible_user_id: null,
        stopped_by: "nobody_responsible",
      }),
    ];
    renderPage();
    await waitFor(async () =>
      expect(await findRows()).toEqual([
        "Posts checkWeekdays at 9:00 AM · You're responsibleOn",
        "Links checkWeekdays at 9:00 AM · Nadia is responsibleOn",
        "ReportWeekdays at 9:00 AMOff",
        "DigestMondays, between 9:00 and 10:00 AM · Has a question firstOff",
        "OrphanWeekdays at 9:00 AM · Needs someone responsibleNot running",
      ]),
    );
  });

  it("opens a routine, keeps it in the address, and closes it again", async () => {
    routines = [
      routine("Posts check", { connection_ids: ["c1"], from_roster: true }),
    ];
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: /^Posts check/ }),
    );

    const sheet = await screen.findByRole("dialog", { name: "Posts check" });
    expect(within(sheet).getByText("Do the posts check.")).toBeDefined();
    expect(
      within(sheet).getByText(
        "You're responsible. It runs on your usage in Acme.",
      ),
    ).toBeDefined();
    expect(within(sheet).getByText("Came with Maria")).toBeDefined();
    expect(within(sheet).getByText("Notion")).toBeDefined();
    expect(within(sheet).getByText("Design wiki")).toBeDefined();

    expect(
      await within(sheet).findByRole("button", {
        name: /^Its runs\s*Has not run yet/,
      }),
    ).toBeDefined();

    await userEvent.click(within(sheet).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("opens the routine a link names, with its open questions", async () => {
    routines = [
      routine("Digest", {
        enabled: false,
        responsible_user_id: null,
        asks: ["Which pages matter?"],
      }),
    ];
    renderPage("?tab=routines&routine=Digest");
    const sheet = await screen.findByRole("dialog", { name: "Digest" });
    expect(
      within(sheet).getByRole("heading", {
        name: "Before it can be switched on",
      }),
    ).toBeDefined();
    expect(within(sheet).getByText("Which pages matter?")).toBeDefined();
    expect(within(sheet).getByText("No connection")).toBeDefined();
  });

  it.each([
    [
      "nobody_responsible" as const,
      null,
      "Nobody is responsible for it, so it doesn't run.",
    ],
    [
      "not_a_manager" as const,
      "nadia",
      "Nadia Rahman no longer manages Design's experts, so it doesn't run.",
    ],
  ])("says why one that is on doesn't run: %s", async (reason, who, words) => {
    routines = [
      routine("Orphan", { stopped_by: reason, responsible_user_id: who }),
    ];
    renderPage("?tab=routines&routine=Orphan");
    const sheet = await screen.findByRole("dialog", { name: "Orphan" });
    expect(await within(sheet).findByText(words)).toBeDefined();
  });

  it("says over the rows that a paused expert runs nothing", async () => {
    serveExpert(MANAGER, { paused_at: new Date("2026-12-28T00:00:00Z") });
    routines = [routine("Posts check")];
    renderPage();
    expect(
      await screen.findByText("Nothing runs while Maria is paused."),
    ).toBeDefined();
  });

  it.each([
    [
      "someone who manages",
      MANAGER,
      "A routine is work Maria does at set times. Everyone in Design can read what comes of it.",
    ],
    ["a member", MEMBER, "Nadia Rahman manages Design's experts."],
  ])("explains an empty tab to %s", async (_, permissions, words) => {
    serveExpert(permissions);
    renderPage();
    expect(await screen.findByText("No routines yet")).toBeDefined();
    expect(await screen.findByText(words)).toBeDefined();
  });

  it("tries again when only the routines fail to load", async () => {
    let isDown = true;
    routines = [routine("Posts check")];
    server.use(
      http.get(ROUTINES_URL, () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json({ routines, permissions: MANAGER }),
      ),
    );
    renderPage();
    expect(
      await screen.findByText("Couldn't load Maria's routines."),
    ).toBeDefined();
    isDown = false;
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("button", { name: /^Posts check/ }),
    ).toBeDefined();
  });

  it("counts them on the Overview, which opens the tab", async () => {
    routines = [routine("One"), routine("Two"), routine("Three")];
    routines[2].enabled = false;
    renderPage("");
    const tile = await screen.findByRole("button", {
      name: /^Routines\s*2 on/,
    });
    expect(tile.textContent).toBe("Routines2 on1 is switched off");
    await userEvent.click(tile);
    expect(
      await screen.findByRole("region", { name: "Routines" }),
    ).toBeDefined();
  });
});
