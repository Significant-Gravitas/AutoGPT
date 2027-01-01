import { getListTeamExpertConnectionsMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV2ListWorkspaceMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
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
import {
  NuqsTestingAdapter,
  type OnUrlUpdateFunction,
} from "nuqs/adapters/testing";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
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

function renderPage(
  search = "?tab=routines",
  onUrlUpdate?: OnUrlUpdateFunction,
) {
  render(
    <NuqsTestingAdapter
      searchParams={search}
      onUrlUpdate={onUrlUpdate}
      hasMemory
    >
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
    expect(await within(sheet).findByText("Notion")).toBeDefined();
    expect(within(sheet).getByText("Design wiki")).toBeDefined();

    expect(
      await within(sheet).findByRole("button", {
        name: /^Its runs\s*Has not run yet/,
      }),
    ).toBeDefined();

    await userEvent.click(within(sheet).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it.each([
    ["ran", { session_id: "chat" }, /^Its runs\s*Last ran today at /],
    [
      "failed, and its chat was deleted",
      { status: "failed", reason: "It ran out of time." },
      /^Its runs\s*Last ran today at /,
    ],
    ["is still going", { status: "running", ended_at: null }, /Running now$/],
    [
      "never started",
      { status: "failed", ended_at: new Date(0) },
      /^Its runs\s*Didn't run /,
    ],
    [
      "left nothing to tell by",
      { status: "failed" },
      /^Its runs\s*No record of its run today at /,
    ],
  ])("says of a routine's latest run that it %s", async (_, over, name) => {
    vi.useFakeTimers({
      toFake: ["Date"],
      now: new Date("2026-12-30T12:00:00Z"),
    });
    onTestFinished(() => void vi.useRealTimers());
    const ended = new Date();
    const started =
      "ended_at" in over && over.ended_at
        ? over.ended_at
        : new Date(ended.getTime() - 1);
    routines = [routine("Posts check")];
    runs = [
      {
        id: "a",
        routine_id: "posts",
        title: "Posts check",
        status: "succeeded",
        reason: null,
        started_at: started,
        ended_at: ended,
        responsible_user_id: "nadia",
        result: null,
        session_id: null,
        ...over,
      },
    ];
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: /^Posts check/ }),
    );
    expect(await screen.findByRole("button", { name })).toBeDefined();
  });

  it("leads from an open routine to its runs alone", async () => {
    routines = [routine("Posts check"), routine("Links check")];
    const asked: (string | null)[] = [];
    server.use(
      http.get(`${EXPERT_URL}/runs`, ({ request }) => {
        asked.push(new URL(request.url).searchParams.get("routine_id"));
        return HttpResponse.json({ runs, has_more: false, next_before: null });
      }),
    );
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: /^Links check/ }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: /^Its runs/ }),
    );
    expect(await screen.findByText("Only “Links check”")).toBeDefined();
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(new Set(asked)).toEqual(new Set(["Links check"]));
  });

  it("gives the keyboard back to the row it was opened from", async () => {
    routines = [routine("Posts check"), routine("Links check")];
    renderPage();
    const row = await screen.findByRole("button", { name: /^Links check/ });
    row.focus();
    await userEvent.keyboard("{Enter}");
    await screen.findByRole("dialog", { name: "Links check" });
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(document.activeElement).toBe(row);
  });

  it("doesn't say that a routine uses nothing when that isn't known", async () => {
    let isDown = true;
    routines = [routine("Posts check", { connection_ids: ["c1"] })];
    server.use(
      http.get(`${ROUTINES_URL.replace("routines", "connections")}`, () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json({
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
      ),
    );
    renderPage("?tab=routines&routine=Posts check");
    const sheet = await screen.findByRole("dialog", { name: "Posts check" });
    expect(
      await within(sheet).findByText("Couldn't load Maria's connections."),
    ).toBeDefined();
    expect(within(sheet).queryByText("No connection")).toBeNull();

    isDown = false;
    await userEvent.click(
      within(sheet).getByRole("button", { name: "Try again" }),
    );
    expect(await within(sheet).findByText("Design wiki")).toBeDefined();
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
    [
      "not_a_manager" as const,
      "user-lee",
      "You no longer manage Design's experts, so it doesn't run.",
    ],
    [
      "not_a_manager" as const,
      "somebody-who-left",
      "Whoever was responsible no longer manages Design's experts, so it doesn't run.",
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
    // Without a "0" beside the heading.
    expect(screen.queryByText("0")).toBeNull();
    expect(await screen.findByText(words)).toBeDefined();
  });

  it("leaves out who to ask while that isn't known", async () => {
    serveExpert(MEMBER);
    server.use(getGetV2ListWorkspaceMembersMockHandler([]));
    renderPage();
    const title = await screen.findByText("No routines yet");
    expect(title.parentElement?.textContent).toBe("No routines yet");
  });

  it("opens a routine from the bottom on a phone, too", async () => {
    const width = window.innerWidth;
    window.innerWidth = 390;
    onTestFinished(() => {
      window.innerWidth = width;
    });
    routines = [routine("Posts check")];
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: /^Posts check/ }),
    );
    const drawer = await screen.findByRole("dialog", { name: "Posts check" });
    expect(within(drawer).getByText("Do the posts check.")).toBeDefined();
  });

  it("closes the open routine with its tab", async () => {
    const urls = vi.fn<OnUrlUpdateFunction>();
    routines = [routine("Posts check")];
    renderPage("?tab=routines&routine=gone", urls);
    await userEvent.click(await screen.findByRole("tab", { name: "Limits" }));
    await waitFor(() =>
      expect(urls.mock.lastCall?.[0].queryString).toBe("?tab=limits"),
    );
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

  it.each([
    [1, "2 on", "1 isn't running"],
    [2, "1 on", "2 aren't running"],
  ])(
    "doesn't count %i without anybody responsible as on",
    async (count, value, detail) => {
      routines = [routine("One"), routine("Two"), routine("Three")];
      for (const stopped of routines.slice(0, count)) {
        stopped.stopped_by = "nobody_responsible";
        stopped.responsible_user_id = null;
      }
      // Beside it, one that is switched off isn't worth a word.
      routines.push(routine("Four", { enabled: false }));
      renderPage("");
      const tile = await screen.findByRole("button", {
        name: new RegExp(`^Routines\\s*${value}`),
      });
      expect(tile.textContent).toBe(`Routines${value}${detail}`);
    },
  );

  it("says of one that ran its single time that it is done, and doesn't count it as on", async () => {
    const at = new Date("2026-12-01T09:00:00Z");
    routines = [
      routine("Launch", {
        crons: [],
        timezone: null,
        run_at: at,
        ran_at: at,
        enabled: false,
        responsible_user_id: null,
      }),
      routine("Posts check"),
    ];
    renderPage("");
    const tile = await screen.findByRole("button", {
      name: /^Routines\s*1 on/,
    });
    expect(tile.textContent).toBe("Routines1 on1 is done");
    await userEvent.click(tile);
    const row = await screen.findByRole("button", { name: /^Launch/ });
    expect(row.textContent).toMatch(/^LaunchRan once, on .*Done$/);
  });

  it("says on the Overview that nothing runs while the expert is paused", async () => {
    serveExpert(MANAGER, { paused_at: new Date("2026-12-28T00:00:00Z") });
    routines = [routine("One")];
    renderPage("");
    const tile = await screen.findByRole("button", {
      name: /^Routines\s*1 on/,
    });
    expect(tile.textContent).toBe(
      "Routines1 onNothing runs while Maria is paused",
    );
  });

  it("says on the Overview when the routines can't be read", async () => {
    server.use(
      http.get(ROUTINES_URL, () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    renderPage("");
    // The tile beside it can say the same of what was spent.
    const tile = await screen.findByRole("button", { name: /^Routines/ });
    expect(await within(tile).findByText("Couldn't load")).toBeDefined();
  });

  it("asks nothing about routines for somebody outside the team", async () => {
    const asked = vi.fn();
    server.use(
      http.get(ROUTINES_URL, () => {
        asked();
        return HttpResponse.json({ detail: "Join" }, { status: 403 });
      }),
    );
    serveExpert({ ...MEMBER, access: "view" });
    renderPage("");
    expect(
      await screen.findByText("Join Design to see what Maria does."),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Routines/ })).toBeNull();
    expect(asked).not.toHaveBeenCalled();
  });
});
