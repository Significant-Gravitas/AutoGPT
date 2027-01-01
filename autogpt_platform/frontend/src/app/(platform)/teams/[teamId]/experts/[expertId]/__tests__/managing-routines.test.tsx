import { getListTeamExpertConnectionsMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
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
  routine,
  serveExpert,
  serveTeam,
} from "./fixtures";

const ROUTINES_URL = `${EXPERT_URL}/routines`;
const NOTICE =
  "It runs on your usage in Acme. It may use Design wiki (notion).";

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

const work = vi.hoisted(() => ({
  stoppedPlan: null as { state: string } | null,
  orgName: "Acme",
  isLoading: false,
  offReason: null as string | null,
}));
vi.mock("@/services/org-team/useOrgWork", () => ({ useOrgWork: () => work }));

let routines: TeamExpertRoutine[];
let sent: { what: string; body: unknown }[];

const off = (title: string, over: Partial<TeamExpertRoutine> = {}) =>
  routine(title, {
    enabled: false,
    responsible_user_id: null,
    notice: NOTICE,
    ...over,
  });

function put(id: unknown, over: Partial<TeamExpertRoutine>) {
  routines = routines.map((one) => (one.id === id ? { ...one, ...over } : one));
  return routines.find((one) => one.id === id);
}

async function note(
  what: string,
  request: Request,
): Promise<Partial<TeamExpertRoutine>> {
  const text = await request.text();
  const body = text ? JSON.parse(text) : null;
  sent.push({ what, body });
  return body;
}

function connection(id: string, title: string, service: string) {
  return {
    id,
    title,
    provider: service.toLowerCase(),
    type: "oauth2" as const,
    service: service.toLowerCase(),
    service_name: service,
    service_icon: null,
    owner: "team" as const,
  };
}

function renderPage(search = "?tab=routines") {
  render(
    <NuqsTestingAdapter searchParams={search} hasMemory>
      <TeamExpertPage />
      <Toaster />
    </NuqsTestingAdapter>,
  );
}

beforeEach(() => {
  openCompany();
  work.offReason = null;
  work.stoppedPlan = null;
  routines = [];
  sent = [];
  serveExpert();
  serveTeam();
  server.use(
    http.get(`${EXPERT_URL}/runs`, () =>
      HttpResponse.json({ runs: [], has_more: false, next_before: null }),
    ),
    getListTeamExpertConnectionsMockHandler({
      connections: [
        connection("c1", "Design wiki", "Notion"),
        connection("c2", "Acme site", "GitHub"),
      ],
      permissions: MANAGER,
    }),
    http.get(ROUTINES_URL, () =>
      HttpResponse.json({ routines, permissions: MANAGER }),
    ),
    http.post(ROUTINES_URL, async ({ request }) => {
      const wanted = await note("add", request);
      const added = off("New", { ...wanted, id: "new" });
      routines = [...routines, added];
      return HttpResponse.json(added);
    }),
    http.post(`${ROUTINES_URL}/:id/enable`, async ({ request, params }) => {
      await note("on", request);
      const on = put(params.id, {
        enabled: true,
        stopped_by: null,
        responsible_user_id: "user-lee",
      });
      return HttpResponse.json({
        routine: on,
        notice: "It runs on your usage in Acme. It may use Acme site (github).",
      });
    }),
    http.post(`${ROUTINES_URL}/:id/disable`, async ({ request, params }) => {
      await note("off", request);
      return HttpResponse.json(
        put(params.id, { enabled: false, responsible_user_id: null }),
      );
    }),
    http.patch(`${ROUTINES_URL}/:id`, async ({ request, params }) => {
      const wanted = await note("change", request);
      const before = routines.find(({ id }) => id === params.id);
      const isTheirs =
        !!before?.enabled &&
        before.responsible_user_id !== "user-lee" &&
        !("title" in wanted);
      const changed = put(params.id, {
        ...wanted,
        ...(isTheirs ? { responsible_user_id: "user-lee" } : {}),
      });
      return HttpResponse.json({
        routine: changed,
        notice: isTheirs ? "It runs on your usage from now on." : null,
      });
    }),
    http.delete(`${ROUTINES_URL}/:id`, async ({ request, params }) => {
      await note("remove", request);
      routines = routines.filter(({ id }) => id !== params.id);
      return new HttpResponse(null, { status: 204 });
    }),
  );
});

afterEach(leaveCompany);

const findSwitch = (title: string) =>
  screen.findByRole("switch", { name: `${title} is on` });
const findDialog = (name: string) => screen.findByRole("dialog", { name });

describe("Managing the routines of a team's expert", () => {
  it("switches one off at once", async () => {
    routines = [routine("Posts check")];
    renderPage();
    await userEvent.click(await findSwitch("Posts check"));
    expect(await screen.findByText("“Posts check” is off")).toBeDefined();
    expect(sent).toEqual([{ what: "off", body: null }]);
    expect((await findSwitch("Posts check")).getAttribute("aria-checked")).toBe(
      "false",
    );
  });

  it("asks before one runs on your usage, with what it had", async () => {
    routines = [off("Report", { connection_ids: ["c1"] })];
    renderPage();
    await userEvent.click(await findSwitch("Report"));

    const dialog = await findDialog("Switch on “Report”?");
    expect(within(dialog).getByText("Do the report.")).toBeDefined();
    expect(
      within(dialog)
        .getAllByRole("listitem")
        .slice(-2)
        .map((item) => item.textContent),
    ).toEqual([
      "It runs on your usage in Acme.",
      "It may use Design wiki (notion).",
    ]);
    const wiki = await within(dialog).findByRole("checkbox", {
      name: "Notion, Design wiki",
    });
    expect(wiki.getAttribute("aria-checked")).toBe("true");
    expect(sent).toEqual([]);

    await userEvent.click(
      within(dialog).getByRole("button", { name: "Switch it on" }),
    );
    expect(await screen.findByText("“Report” is on")).toBeDefined();
    expect(screen.getByText("You're responsible for it.")).toBeDefined();
    expect(sent).toEqual([
      { what: "on", body: { version: "v1", connection_ids: ["c1"] } },
    ]);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("says where to choose connections when there are none yet", async () => {
    server.use(
      getListTeamExpertConnectionsMockHandler({
        connections: [],
        permissions: MANAGER,
      }),
    );
    routines = [off("Report")];
    renderPage();
    await userEvent.click(await findSwitch("Report"));
    const dialog = await findDialog("Switch on “Report”?");
    expect(
      await within(dialog).findByText(
        "Maria can use no connection yet. Choose them on the Connections tab.",
      ),
    ).toBeDefined();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Switch it on" }),
    );
    await waitFor(() =>
      expect(sent).toEqual([
        { what: "on", body: { version: "v1", connection_ids: [] } },
      ]),
    );
  });

  it("shows what another choice means once it is on, and can undo it", async () => {
    routines = [off("Report", { connection_ids: ["c1"] })];
    renderPage();
    await userEvent.click(await findSwitch("Report"));
    const dialog = await findDialog("Switch on “Report”?");
    await userEvent.click(
      await within(dialog).findByRole("checkbox", {
        name: "Notion, Design wiki",
      }),
    );
    await userEvent.click(
      within(dialog).getByRole("checkbox", { name: "GitHub, Acme site" }),
    );
    expect(
      within(dialog).getByText(/^This note is for what was ticked before\./),
    ).toBeDefined();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Switch it on" }),
    );

    const after = await findDialog("“Report” is on");
    expect(
      within(after).getByText("It may use Acme site (github)."),
    ).toBeDefined();
    await userEvent.click(
      within(after).getByRole("button", { name: "Switch it off" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(sent).toEqual([
      { what: "on", body: { version: "v1", connection_ids: ["c2"] } },
      { what: "off", body: null },
    ]);
  });

  it("shows the routine as it is now when it changed meanwhile", async () => {
    routines = [off("Report")];
    server.use(
      http.post(`${ROUTINES_URL}/:id/enable`, () => {
        put("Report", { version: "v2", prompt: "Something else." });
        return HttpResponse.json({ detail: "Changed." }, { status: 409 });
      }),
    );
    renderPage();
    await userEvent.click(await findSwitch("Report"));
    const dialog = await findDialog("Switch on “Report”?");
    await waitFor(() =>
      expect(
        within(dialog)
          .getByRole("button", { name: "Switch it on" })
          .hasAttribute("disabled"),
      ).toBe(false),
    );
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Switch it on" }),
    );
    expect((await within(dialog).findByRole("status")).textContent).toBe(
      "It has changed since you opened this. Here is how it is now.",
    );
    expect(within(dialog).getByText("Something else.")).toBeDefined();
  });

  it("opens one with a question instead of switching it on", async () => {
    routines = [off("Digest", { asks: ["Which pages matter?"] })];
    renderPage();
    await userEvent.click(await findSwitch("Digest"));
    const sheet = await findDialog("Digest");
    expect(within(sheet).getByText("Which pages matter?")).toBeDefined();
    expect(sent).toEqual([]);
  });

  it("takes over one that nobody is responsible for", async () => {
    routines = [
      routine("Orphan", {
        responsible_user_id: null,
        stopped_by: "nobody_responsible",
        connection_ids: ["c1"],
        notice: NOTICE,
      }),
    ];
    renderPage("?tab=routines&routine=Orphan");
    const sheet = await findDialog("Orphan");
    await userEvent.click(
      within(sheet).getByRole("button", { name: "Take it over" }),
    );
    const dialog = await findDialog("Take over “Orphan”?");
    expect(within(dialog).queryByRole("checkbox")).toBeNull();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Take it over" }),
    );
    expect(await screen.findByText("It's yours now")).toBeDefined();
    expect(sent).toEqual([{ what: "on", body: { version: "v1" } }]);
    // The opened routine comes back.
    expect(await findDialog("Orphan")).toBeDefined();
  });

  describe("with a single time that has passed", () => {
    const PASSED = {
      crons: [],
      timezone: null,
      run_at: new Date("2027-06-30T05:00:00Z"),
    };

    beforeEach(() => {
      // Past midnight where Lee is, and still the day before by the browser.
      vi.useFakeTimers({
        toFake: ["Date"],
        now: new Date("2027-07-01T23:30:00Z"),
      });
      return () => void vi.useRealTimers();
    });

    it.each([
      ["switched on", off("Launch", PASSED), "Switch on", "Switch it on"],
      [
        "taken over",
        routine("Launch", {
          ...PASSED,
          responsible_user_id: null,
          stopped_by: "nobody_responsible",
        }),
        "Take over",
        "Take it over",
      ],
    ])(
      "gets a new one when it is %s: tomorrow at its hour, where the reader is",
      async (_, launch, title, press) => {
        routines = [launch];
        renderPage("?tab=routines&routine=Launch");
        const sheet = await findDialog("Launch");
        await userEvent.click(
          launch.stopped_by
            ? within(sheet).getByRole("button", { name: press })
            : within(sheet).getByRole("switch"),
        );
        const dialog = await findDialog(`${title} “Launch”?`);
        expect(within(dialog).getByText("New time")).toBeDefined();
        const go = within(dialog).getByRole("button", { name: press });
        await waitFor(() => expect(go.hasAttribute("disabled")).toBe(false));
        await userEvent.click(go);
        await waitFor(() => expect(sent).toHaveLength(1));
        expect(sent[0].body).toMatchObject({
          run_at: "2027-07-03T05:00:00.000Z",
        });
      },
    );

    it("says Done for one that has run, and has no switch for it", async () => {
      routines = [off("Launch", { ...PASSED, ran_at: PASSED.run_at })];
      renderPage();
      expect(await screen.findByText("Done")).toBeDefined();
      expect(screen.queryByRole("switch")).toBeNull();
      await userEvent.click(screen.getByRole("button", { name: /^Launch/ }));
      const sheet = await findDialog("Launch");
      expect(within(sheet).queryByRole("switch")).toBeNull();
      expect(
        within(sheet).getByRole("button", { name: "Change" }),
      ).toBeDefined();
    });
  });

  it("adds one, which then asks to be switched on", async () => {
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Add a routine" }),
    );
    const dialog = await findDialog("Add a routine");
    const add = within(dialog).getByRole("button", { name: "Add routine" });
    expect(add.hasAttribute("disabled")).toBe(true);
    await userEvent.type(within(dialog).getByLabelText("Name"), "Weekly look");
    await userEvent.type(
      within(dialog).getByLabelText("What should Maria do?"),
      "Read the site.",
    );
    await userEvent.click(add);
    expect(await findDialog("Switch on “Weekly look”?")).toBeDefined();
    expect(sent).toEqual([
      {
        what: "add",
        body: {
          title: "Weekly look",
          prompt: "Read the site.",
          crons: ["0 9 * * *"],
        },
      },
    ]);
  });

  it("adds one that runs once, at a time where the reader is", async () => {
    vi.useFakeTimers({
      toFake: ["Date"],
      now: new Date("2027-07-01T12:00:00Z"),
    });
    onTestFinished(() => void vi.useRealTimers());
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Add a routine" }),
    );
    const dialog = await findDialog("Add a routine");
    await userEvent.type(within(dialog).getByLabelText("Name"), "Launch");
    await userEvent.type(
      within(dialog).getByLabelText("What should Maria do?"),
      "Read the site.",
    );
    await userEvent.click(within(dialog).getByRole("tab", { name: "Once" }));
    const add = within(dialog).getByRole("button", { name: "Add routine" });
    expect(add.hasAttribute("disabled")).toBe(true);

    await userEvent.click(within(dialog).getByLabelText("Day and time"));
    await userEvent.click(
      await screen.findByRole("button", { name: /July 15/ }),
    );
    await userEvent.click(within(dialog).getByLabelText("Day and time"));
    fireEvent.change(await screen.findByLabelText("Time"), {
      target: { value: "09:30" },
    });
    await userEvent.click(add);
    // Summer time in London, and not in the browser.
    await waitFor(() =>
      expect(sent).toEqual([
        {
          what: "add",
          body: {
            title: "Launch",
            prompt: "Read the site.",
            run_at: "2027-07-15T08:30:00.000Z",
          },
        },
      ]),
    );
  });

  it("renames one that is on without making anybody new responsible", async () => {
    routines = [routine("Links", { responsible_user_id: "nadia" })];
    renderPage("?tab=routines&routine=Links");
    await userEvent.click(
      within(await findDialog("Links")).getByRole("button", { name: "Change" }),
    );
    const dialog = await findDialog("Change “Links”");
    await userEvent.type(within(dialog).getByLabelText("Name"), " check");
    expect(within(dialog).queryByText("What you take on")).toBeNull();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Save changes" }),
    );
    expect(
      await screen.findByText(
        "It has a new name and goes on as before, for whoever is responsible for it.",
      ),
    ).toBeDefined();
    expect(sent).toEqual([{ what: "change", body: { title: "Links check" } }]);
  });

  it("keeps its own time after a look at the picker", async () => {
    routines = [
      routine("Links", { crons: ["0 16 * * 5"], responsible_user_id: "nadia" }),
    ];
    renderPage("?tab=routines&routine=Links");
    await userEvent.click(
      within(await findDialog("Links")).getByRole("button", { name: "Change" }),
    );
    const dialog = await findDialog("Change “Links”");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Change the time" }),
    );
    expect(within(dialog).getByText("Now: Fridays at 4:00 PM")).toBeDefined();
    expect(
      within(dialog).getByText("Saving makes you responsible for it."),
    ).toBeDefined();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Keep it" }),
    );
    expect(within(dialog).queryByRole("tab", { name: "Repeats" })).toBeNull();
    expect(within(dialog).queryByText(/^Saving makes you/)).toBeNull();
    await userEvent.type(within(dialog).getByLabelText("Name"), " check");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Save changes" }),
    );
    expect(await screen.findByText("Saved")).toBeDefined();
    expect(sent).toEqual([{ what: "change", body: { title: "Links check" } }]);
  });

  it("sends another time only when the picker stays open", async () => {
    routines = [routine("Links", { crons: ["0 16 * * 5"] })];
    renderPage("?tab=routines&routine=Links");
    await userEvent.click(
      within(await findDialog("Links")).getByRole("button", { name: "Change" }),
    );
    const dialog = await findDialog("Change “Links”");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Change the time" }),
    );
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Save changes" }),
    );
    expect(await screen.findByText("Saved")).toBeDefined();
    expect(sent).toEqual([{ what: "change", body: { crons: ["0 9 * * *"] } }]);
  });

  it("says before saving that other instructions make you responsible", async () => {
    routines = [
      routine("Links", { responsible_user_id: "nadia", notice: NOTICE }),
    ];
    renderPage("?tab=routines&routine=Links");
    await userEvent.click(
      within(await findDialog("Links")).getByRole("button", { name: "Change" }),
    );
    const dialog = await findDialog("Change “Links”");
    await userEvent.type(
      within(dialog).getByLabelText("What should Maria do?"),
      " Twice.",
    );
    expect(
      within(dialog).getByText("Saving makes you responsible for it."),
    ).toBeDefined();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Save changes" }),
    );
    const after = await findDialog("“Links” is on");
    expect(
      within(after).getByText("It runs on your usage from now on."),
    ).toBeDefined();
    expect(sent).toEqual([
      { what: "change", body: { prompt: "Do the links. Twice." } },
    ]);
  });

  it("removes one after a warning that it can't come back", async () => {
    routines = [routine("Posts check", { from_roster: true }), routine("Two")];
    renderPage("?tab=routines&routine=Posts%20check");
    await userEvent.click(
      within(await findDialog("Posts check")).getByRole("button", {
        name: "Remove",
      }),
    );
    const dialog = await findDialog("Remove “Posts check”?");
    expect(
      within(dialog).getByText(
        "It came with Maria. Once removed, it can't be brought back.",
      ),
    ).toBeDefined();
    expect(
      within(dialog).getByRole("button", { name: "Switch it off instead" }),
    ).toBeDefined();
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Remove" }),
    );
    expect(await screen.findByText("“Posts check” was removed")).toBeDefined();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(screen.queryByRole("switch", { name: /Posts check/ })).toBeNull();
    expect(await findSwitch("Two")).toBeDefined();
  });

  it("switches off, but starts nothing once the plan has stopped, and says why", async () => {
    work.offReason = "Acme's plan has ended.";
    work.stoppedPlan = { state: "ended" };
    routines = [
      routine("Posts check"),
      off("Report"),
      routine("Orphan", {
        responsible_user_id: null,
        stopped_by: "nobody_responsible",
      }),
    ];
    renderPage("?tab=routines&routine=Orphan");
    const sheet = await findDialog("Orphan");
    const takeOver = within(sheet).getByRole("button", {
      name: "Take it over",
    });
    expect(takeOver.hasAttribute("disabled")).toBe(true);
    await userEvent.click(within(sheet).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    expect(
      screen.getByText("Nothing runs until the plan is renewed."),
    ).toBeDefined();
    const report = await findSwitch("Report");
    expect(report.hasAttribute("disabled")).toBe(true);
    const add = screen.getByRole("button", { name: "Add a routine" });
    expect(add.hasAttribute("disabled")).toBe(true);
    for (const control of [report, add]) {
      const frame = control.closest<HTMLElement>(
        '[data-testid="read-only-reason"]',
      );
      act(() => frame?.focus());
      expect((await screen.findByRole("tooltip")).textContent).toBe(
        "Acme's plan has ended.",
      );
      act(() => frame?.blur());
      await waitFor(() => expect(screen.queryByRole("tooltip")).toBeNull());
    }

    await userEvent.click(await findSwitch("Posts check"));
    expect(await screen.findByText("“Posts check” is off")).toBeDefined();
  });

  it("says in the server's words why it was refused", async () => {
    routines = [off("Report")];
    server.use(
      http.post(`${ROUTINES_URL}/:id/enable`, () =>
        HttpResponse.json(
          { detail: "Acme has no plan, so nothing can run." },
          { status: 402 },
        ),
      ),
    );
    renderPage();
    await userEvent.click(await findSwitch("Report"));
    const dialog = await findDialog("Switch on “Report”?");
    await within(dialog).findByRole("checkbox", {
      name: "Notion, Design wiki",
    });
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Switch it on" }),
    );
    expect(
      await screen.findByText("Acme has no plan, so nothing can run."),
    ).toBeDefined();
  });

  it("offers a member nothing to manage", async () => {
    serveExpert(MEMBER);
    routines = [routine("Posts check")];
    renderPage("?tab=routines&routine=Posts%20check");
    const sheet = await findDialog("Posts check");
    expect(within(sheet).queryByRole("switch")).toBeNull();
    expect(within(sheet).queryByRole("button", { name: "Change" })).toBeNull();
    expect(within(sheet).queryByRole("button", { name: "Remove" })).toBeNull();
    expect(screen.queryByText("Add a routine")).toBeNull();
  });
});
