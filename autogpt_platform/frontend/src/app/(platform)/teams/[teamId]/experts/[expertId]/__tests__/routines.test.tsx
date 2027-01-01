import {
  getGetTeamExpertMockHandler,
  getListTeamExpertConnectionsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
import {
  getGetV2GetWorkspaceDetailsMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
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

const ROUTINES_URL =
  "*/api/orgs/org-acme/workspaces/design/experts/maria/routines";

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

const MARIA: TeamExpert = {
  id: "maria",
  organization_id: "org-acme",
  team_id: "design",
  created_at: new Date("2025-11-12T12:00:00Z"),
  created_by_user_id: "user-lee",
  source_template_id: "template-maria",
  name: "Maria",
  avatar_url: null,
  color: "",
  role: "Marketing",
  job_title: null,
  tagline: null,
  bio: null,
  categories: [],
  identity: "",
  voice_preferences: "",
  boundaries: "",
  workflows: [],
  budgets: null,
  connected_providers: [],
  soul_version: "as-read",
  paused_at: null,
  setup_status: "ready",
  setup_failures: [],
};
const MANAGER: TeamExpertPermissions = {
  access: "team_admin",
  can_manage: true,
  can_stop: true,
  can_chat: false,
};
const MEMBER: TeamExpertPermissions = {
  access: "team_member",
  can_manage: false,
  can_stop: false,
  can_chat: false,
};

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

function serveExpert(
  permissions: TeamExpertPermissions,
  over: Partial<TeamExpert> = {},
) {
  server.use(
    getGetTeamExpertMockHandler({
      expert: { ...MARIA, ...over },
      permissions,
    }),
  );
}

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

function person(id: string, name: string, isAdmin = false) {
  return {
    id,
    user_id: id,
    email: `${id}@example.com`,
    name,
    is_owner: false,
    is_admin: isAdmin,
    is_billing_manager: false,
    joined_at: new Date("2025-10-01T00:00:00Z"),
  };
}

beforeEach(() => {
  openCompany();
  routines = [];
  serveExpert(MANAGER);
  server.use(
    getGetV1GetUserTimezoneMockHandler({ timezone: "Europe/London" }),
    getGetV2ListOrganizationMembersMockHandler([
      { ...person("user-lee", "Lee Chen"), is_you: true },
      { ...person("nadia", "Nadia Rahman"), is_you: false },
    ]),
    getGetV2ListWorkspaceMembersMockHandler([
      person("nadia", "Nadia Rahman", true),
    ]),
    getGetV2GetWorkspaceDetailsMockHandler({
      id: "design",
      name: "Design",
      slug: null,
      description: null,
      is_default: false,
      join_policy: "OPEN",
      org_id: "org-acme",
      member_count: 5,
      is_member: true,
      created_at: new Date("2025-10-01T00:00:00Z"),
    }),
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

    await userEvent.click(within(sheet).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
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
