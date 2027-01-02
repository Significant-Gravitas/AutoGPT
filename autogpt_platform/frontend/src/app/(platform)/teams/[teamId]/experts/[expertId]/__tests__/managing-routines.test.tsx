import { getGetV1GetUserTimezoneMockHandler } from "@/app/api/__generated__/endpoints/auth/auth.msw";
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
import { QueryClient } from "@tanstack/react-query";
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

const MEANWHILE = "Somebody has changed this routine meanwhile.";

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
/** Whether the served version also changes with the switch. */
let isSwitchInVersion = false;
/** What the server did, and what it was asked for. */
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

async function read(request: Request): Promise<Partial<TeamExpertRoutine>> {
  const text = await request.text();
  return text ? JSON.parse(text) : {};
}

function asServed(one: TeamExpertRoutine | undefined) {
  return one && isSwitchInVersion
    ? { ...one, version: `${one.version}-${one.enabled ? "on" : "off"}` }
    : one;
}

/** The server's answer to what was decided on another version, or about one that
 *  is gone. */
function refuse(id: unknown, version: unknown) {
  const now = asServed(routines.find((one) => one.id === id));
  if (!now) {
    return HttpResponse.json({ detail: "Routine not found" }, { status: 404 });
  }
  if (!version || version === now.version) return null;
  return HttpResponse.json(
    { detail: MEANWHILE, code: "routine_changed", routine: now },
    { status: 409 },
  );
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
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <NuqsTestingAdapter searchParams={search} hasMemory>
      <TeamExpertPage />
      <Toaster />
    </NuqsTestingAdapter>,
    { queryClient },
  );
  /** As coming back to the window does. */
  return () => act(() => queryClient.invalidateQueries());
}

beforeEach(() => {
  openCompany();
  work.offReason = null;
  work.stoppedPlan = null;
  routines = [];
  isSwitchInVersion = false;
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
      HttpResponse.json({
        routines: routines.map(asServed),
        permissions: MANAGER,
      }),
    ),
    http.post(ROUTINES_URL, async ({ request }) => {
      const wanted = await read(request);
      sent.push({ what: "add", body: wanted });
      const added = off("New", { ...wanted, id: "new" });
      routines = [...routines, added];
      return HttpResponse.json(added);
    }),
    http.post(`${ROUTINES_URL}/:id/enable`, async ({ request, params }) => {
      const body = await read(request);
      const refused = refuse(params.id, body.version);
      if (refused) return refused;
      sent.push({ what: "on", body });
      const on = put(params.id, {
        enabled: true,
        stopped_by: null,
        responsible_user_id: "user-lee",
      });
      return HttpResponse.json({
        routine: asServed(on),
        notice: "It runs on your usage in Acme. It may use Acme site (github).",
      });
    }),
    http.post(`${ROUTINES_URL}/:id/disable`, async ({ request, params }) => {
      const refused = refuse(params.id, null);
      if (refused) return refused;
      sent.push({ what: "off", body: await read(request) });
      return HttpResponse.json(
        asServed(put(params.id, { enabled: false, responsible_user_id: null })),
      );
    }),
    http.patch(`${ROUTINES_URL}/:id`, async ({ request, params }) => {
      const { version, ...wanted } = await read(request);
      const refused = refuse(params.id, version);
      if (refused) return refused;
      sent.push({ what: "change", body: { version, ...wanted } });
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
        routine: asServed(changed),
        notice: isTheirs ? "It runs on your usage from now on." : null,
      });
    }),
    http.delete(`${ROUTINES_URL}/:id`, async ({ request, params }) => {
      const version = new URL(request.url).searchParams.get("version");
      const refused = refuse(params.id, version);
      if (refused) return refused;
      sent.push({ what: "remove", body: { version } });
      routines = routines.filter(({ id }) => id !== params.id);
      return new HttpResponse(null, { status: 204 });
    }),
  );
});

afterEach(leaveCompany);

const findSwitch = (title: string) =>
  screen.findByRole("switch", { name: title });
async function pickHour(hour: string) {
  const field = document.getElementById("time-hour");
  if (!field) throw new Error("There is no hour to pick");
  await userEvent.click(field);
  await userEvent.click(await screen.findByRole("option", { name: hour }));
}
const findDialog = (name: string) => screen.findByRole("dialog", { name });

describe("Managing the routines of a team's expert", () => {
  it("switches one off at once", async () => {
    routines = [routine("Posts check")];
    renderPage();
    await userEvent.click(await findSwitch("Posts check"));
    expect(await screen.findByText("“Posts check” is off")).toBeDefined();
    expect(sent).toEqual([{ what: "off", body: {} }]);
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
    // Nobody chose anything, so nothing is said of connections.
    expect(sent).toEqual([{ what: "on", body: { version: "v1" } }]);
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
      expect(sent).toEqual([{ what: "on", body: { version: "v1" } }]),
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
      { what: "off", body: {} },
    ]);
  });

  it("shows the routine as it is now when it changed meanwhile", async () => {
    routines = [off("Report")];
    server.use(
      http.post(
        `${ROUTINES_URL}/:id/enable`,
        () => {
          put("Report", { version: "v2", prompt: "Something else." });
          return HttpResponse.json({ detail: "Changed." }, { status: 409 });
        },
        { once: true },
      ),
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

    await userEvent.click(
      within(dialog).getByRole("button", { name: "Switch it on" }),
    );
    expect(await screen.findByText("“Report” is on")).toBeDefined();
    expect(sent).toEqual([{ what: "on", body: { version: "v2" } }]);
  });

  it("opens one with a question instead of switching it on", async () => {
    routines = [off("Digest", { asks: ["Which pages matter?"] })];
    renderPage();
    await userEvent.click(await findSwitch("Digest"));
    const sheet = await findDialog("Digest");
    expect(within(sheet).getByText("Which pages matter?")).toBeDefined();
    // Opened already, a press leads to the question.
    await userEvent.click(within(sheet).getByRole("switch"));
    expect(document.activeElement).toBe(
      within(sheet).getByRole("region", {
        name: "Before it can be switched on",
      }),
    );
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
        // Only once Lee's time zone is known; by the browser's it would be July 2.
        await waitFor(() =>
          expect(within(dialog).getByLabelText("New time").textContent).toMatch(
            /Jul 3, 2027 6:00\sAM/,
          ),
        );
        expect(go.hasAttribute("disabled")).toBe(false);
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
      await screen.findByRole("button", { name: "Thursday, July 15th, 2027" }),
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
    expect(sent).toEqual([
      { what: "change", body: { version: "v1", title: "Links check" } },
    ]);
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
    // It begins at that time, so a look makes nobody responsible.
    expect(document.getElementById("time-hour")?.textContent).toBe("4");
    expect(document.getElementById("time-meridiem")?.textContent).toBe("PM");
    const warning = "Saving makes you responsible for it.";
    expect(within(dialog).queryByText(warning)).toBeNull();
    const save = within(dialog).getByRole("button", { name: "Save changes" });
    expect(save.hasAttribute("disabled")).toBe(true);
    await pickHour("5");
    expect(await within(dialog).findByText(warning)).toBeDefined();
    expect(save.hasAttribute("disabled")).toBe(false);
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
    expect(sent).toEqual([
      { what: "change", body: { version: "v1", title: "Links check" } },
    ]);
  });

  it("sends another time that was picked", async () => {
    routines = [routine("Links", { crons: ["0 16 * * 5"] })];
    renderPage("?tab=routines&routine=Links");
    await userEvent.click(
      within(await findDialog("Links")).getByRole("button", { name: "Change" }),
    );
    const dialog = await findDialog("Change “Links”");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Change the time" }),
    );
    await pickHour("3");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Save changes" }),
    );
    expect(await screen.findByText("Saved")).toBeDefined();
    expect(sent).toEqual([
      { what: "change", body: { version: "v1", crons: ["0 15 * * 5"] } },
    ]);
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
      {
        what: "change",
        body: { version: "v1", prompt: "Do the links. Twice." },
      },
    ]);
  });

  describe("when a colleague changes the routine while the form is open", () => {
    const LINKS = {
      responsible_user_id: "nadia",
      prompt: "Follow every link.",
      notice: NOTICE,
    };
    const CHANGED = "It has changed since you opened this.";

    async function openForm(over: Partial<TeamExpertRoutine> = {}) {
      routines = [routine("Links", { ...LINKS, ...over })];
      const readAgain = renderPage("?tab=routines&routine=Links");
      const sheet = await findDialog("Links");
      await userEvent.click(
        within(sheet).getByRole("button", { name: "Change" }),
      );
      const form = within(await findDialog("Change “Links”"));
      return {
        readAgain,
        form,
        name: form.getByLabelText("Name"),
        prompt: form.getByLabelText("What should Maria do?"),
        save: () =>
          userEvent.click(form.getByRole("button", { name: "Save changes" })),
        isSaving: () =>
          form
            .getByRole("button", { name: "Save changes" })
            .hasAttribute("disabled"),
      };
    }

    async function retype(field: HTMLElement, text: string) {
      await userEvent.clear(field);
      await userEvent.type(field, text);
    }

    it("sends a new name alone, and not the old instructions", async () => {
      const { readAgain, form, name, prompt, save } = await openForm();
      await retype(name, "Broken links");
      put("Links", { prompt: "Only the blog.", version: "v2" });
      await readAgain();
      // Nobody typed in it, so it follows.
      await waitFor(() =>
        expect(prompt).toHaveProperty("value", "Only the blog."),
      );
      expect(form.getByText(`${CHANGED} Here is how it is now.`)).toBeDefined();
      await save();
      await waitFor(() =>
        expect(sent).toEqual([
          { what: "change", body: { version: "v2", title: "Broken links" } },
        ]),
      );
    });

    it("keeps a save back that would replace newer instructions, until they were seen", async () => {
      const shown: (string | null)[] = [];
      HTMLElement.prototype.scrollIntoView = function (this: Element) {
        shown.push(this.textContent);
      };
      onTestFinished(() => {
        Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
      });
      const { form, prompt, save } = await openForm();
      await retype(prompt, "Follow the links on the site.");
      put("Links", { prompt: "Only the blog.", version: "v2" });
      await save();
      const line = `${CHANGED} Saving replaces the newer text with yours. Canceling throws your text away.`;
      expect(await form.findByText(line)).toBeDefined();
      expect(form.getByText("Now: Only the blog.")).toBeDefined();
      await waitFor(() => expect(shown).toContain(line));
      expect(prompt).toHaveProperty("value", "Follow the links on the site.");
      expect(sent).toEqual([]);

      await save();
      await waitFor(() =>
        expect(sent).toEqual([
          {
            what: "change",
            body: { version: "v2", prompt: "Follow the links on the site." },
          },
        ]),
      );
    });

    it("replaces nothing that a colleague saves at the last moment", async () => {
      const { form, prompt, save, isSaving } = await openForm();
      await retype(prompt, "Follow the links on the site.");
      // Theirs is there before this one, and after all that the page has read.
      server.use(
        http.patch(
          `${ROUTINES_URL}/:id`,
          () => {
            put("Links", { prompt: "Only the blog.", version: "v2" });
          },
          { once: true },
        ),
      );
      await save();
      expect(
        await form.findByText(
          `${CHANGED} Saving replaces the newer text with yours. Canceling throws your text away.`,
        ),
      ).toBeDefined();
      expect(form.getByText("Now: Only the blog.")).toBeDefined();
      expect(prompt).toHaveProperty("value", "Follow the links on the site.");
      expect(sent).toEqual([]);
      expect(routines[0].prompt).toBe("Only the blog.");

      await waitFor(() => expect(isSaving()).toBe(false));
      await save();
      await waitFor(() =>
        expect(sent).toEqual([
          {
            what: "change",
            body: { version: "v2", prompt: "Follow the links on the site." },
          },
        ]),
      );
    });

    it("shows a colleague's other change first, also when the list can't be read again", async () => {
      const { form, save, isSaving } = await openForm({
        crons: [],
        run_at: new Date("2099-07-16T08:30:00Z"),
      });
      await userEvent.click(
        form.getByRole("button", { name: "Change the time" }),
      );
      await userEvent.click(form.getByRole("tab", { name: "Repeats" }));
      await pickHour("10");
      const now = put("Links", { title: "Broken links", version: "v2" });
      server.use(
        http.patch(
          `${ROUTINES_URL}/:id`,
          () =>
            HttpResponse.json(
              {
                detail: MEANWHILE,
                code: "routine_changed",
                // As the server writes it.
                routine: { ...now, run_at: "2099-07-16T08:30:00Z" },
              },
              { status: 409 },
            ),
          { once: true },
        ),
        http.get(ROUTINES_URL, () =>
          HttpResponse.json({ detail: "Down" }, { status: 500 }),
        ),
      );
      await save();
      // The time is the one they saw, so nothing of theirs replaces a newer one.
      expect(
        await form.findByText(`${CHANGED} Here is how it is now.`),
      ).toBeDefined();
      expect(form.getByLabelText("Name")).toHaveProperty(
        "value",
        "Broken links",
      );
      expect(sent).toEqual([]);

      await waitFor(() => expect(isSaving()).toBe(false));
      await save();
      await waitFor(() =>
        expect(sent).toEqual([
          {
            what: "change",
            body: { version: "v2", crons: ["0 10 * * *"] },
          },
        ]),
      );
    });

    const GONE =
      "It has been removed since you opened this, so your changes can't be saved. Copy anything you want to keep.";

    it.each(["found out by saving", "seen by the page", "at the last moment"])(
      "keeps what was typed over one that was removed: %s",
      async (how) => {
        const { readAgain, form, prompt, save } = await openForm();
        await retype(prompt, "Follow the links on the site.");
        if (how === "at the last moment") {
          server.use(
            http.patch(`${ROUTINES_URL}/:id`, () => {
              routines = [];
              return HttpResponse.json(
                { detail: MEANWHILE, code: "routine_changed", routine: null },
                { status: 409 },
              );
            }),
          );
        } else {
          routines = [];
        }
        if (how === "seen by the page") await readAgain();
        else await save();
        const line = await form.findByText(GONE);
        if (how !== "seen by the page") {
          await waitFor(() =>
            expect(document.activeElement?.contains(line)).toBe(true),
          );
        }
        expect(prompt).toHaveProperty("value", "Follow the links on the site.");
        for (const name of ["Save changes", "Change the time"]) {
          expect(form.queryByRole("button", { name })).toBeNull();
        }
        expect(form.queryByText("Saving makes you responsible for it.")).toBe(
          null,
        );
        const [close] = form
          .getAllByRole("button", { name: "Close" })
          .toReversed();
        await userEvent.click(close);
        await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
        // The line has said it, so no message does.
        expect(screen.queryByText(/was removed/)).toBeNull();
        expect(screen.queryByText("That didn't work")).toBeNull();
        expect(sent).toEqual([]);
      },
    );

    it("keeps what was typed also when a colleague saved the same before", async () => {
      const { readAgain, form, prompt } = await openForm();
      await retype(prompt, "Follow the links on the site.");
      put("Links", { prompt: "Follow the links on the site.", version: "v2" });
      await readAgain();
      expect(
        await form.findByText(`${CHANGED} Here is how it is now.`),
      ).toBeDefined();
      routines = [];
      await readAgain();
      expect(await form.findByText(GONE)).toBeDefined();
      expect(prompt).toHaveProperty("value", "Follow the links on the site.");
      // It stays until they close it, and says nothing else meanwhile.
      const [close] = form
        .getAllByRole("button", { name: "Close" })
        .toReversed();
      await userEvent.click(close);
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      expect(screen.queryByText(/was removed/)).toBeNull();
    });

    it("closes over one that was removed when nothing was typed", async () => {
      const { readAgain } = await openForm();
      routines = [];
      await readAgain();
      expect(
        await screen.findByText("“Links” was removed while you had it open"),
      ).toBeDefined();
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    });

    it("says so for a time that both changed", async () => {
      const { readAgain, form, save } = await openForm();
      await userEvent.click(
        form.getByRole("button", { name: "Change the time" }),
      );
      await pickHour("10");
      put("Links", { crons: ["0 16 * * 5"], version: "v2" });
      await readAgain();
      expect(
        await form.findByText(
          `${CHANGED} Saving replaces the newer time with yours. Canceling keeps the newer one.`,
        ),
      ).toBeDefined();
      expect(form.getByText("Now: Fridays at 4:00 PM")).toBeDefined();
      await save();
      expect(sent).toEqual([]);
      await save();
      await waitFor(() =>
        expect(sent).toEqual([
          {
            what: "change",
            body: { version: "v2", crons: ["0 10 * * 1,2,3,4,5"] },
          },
        ]),
      );
    });

    it("warns before the first save also when the newer text was there already, and anew for the next", async () => {
      const shown: (string | null)[] = [];
      HTMLElement.prototype.scrollIntoView = function (this: Element) {
        shown.push(this.textContent);
      };
      onTestFinished(() => {
        Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
      });
      const { readAgain, form, prompt, save } = await openForm();
      await retype(prompt, "Follow the links on the site.");
      put("Links", { prompt: "Only the blog.", version: "v2" });
      await readAgain();
      expect(await form.findByText("Now: Only the blog.")).toBeDefined();
      expect(shown).toEqual([]);

      await save();
      await waitFor(() => expect(shown).toHaveLength(1));
      expect(document.activeElement?.textContent).toBe(shown[0]);
      expect(sent).toEqual([]);

      put("Links", { prompt: "Only the shop.", version: "v3" });
      await save();
      expect(await form.findByText("Now: Only the shop.")).toBeDefined();
      await waitFor(() => expect(shown).toHaveLength(2));
      expect(sent).toEqual([]);

      await save();
      await waitFor(() => expect(sent).toHaveLength(1));
    });

    it("keeps a save back that would only now make them responsible", async () => {
      const { form, prompt, save } = await openForm({
        enabled: false,
        responsible_user_id: null,
      });
      await retype(prompt, "Follow the links on the site.");
      const warning = "Saving makes you responsible for it.";
      expect(form.queryByText(warning)).toBeNull();
      put("Links", {
        enabled: true,
        responsible_user_id: "nadia",
        version: "v2",
      });
      await save();
      expect(await form.findByText(warning)).toBeDefined();
      expect(sent).toEqual([]);
      await save();
      await waitFor(() => expect(sent).toHaveLength(1));
    });
  });

  describe("when an answer comes late", () => {
    /** Answers switching on only when told to. */
    function holdEnable(status = 200) {
      let arrive = () => {};
      const isHeld = new Promise<void>((resolve) => {
        arrive = resolve;
      });
      onTestFinished(() => arrive());
      server.use(
        http.post(`${ROUTINES_URL}/:id/enable`, async ({ params }) => {
          await isHeld;
          return status === 200
            ? HttpResponse.json({
                routine: put(params.id, { enabled: true }),
                notice: "It may use Acme site (github).",
              })
            : HttpResponse.json({ detail: "It was changed." }, { status });
        }),
      );
      return () => arrive();
    }

    /** Switches "Report" on, doesn't wait for it, and begins another one. */
    async function goOn(tick?: string) {
      routines = [off("Report")];
      renderPage();
      await userEvent.click(await findSwitch("Report"));
      const question = within(await findDialog("Switch on “Report”?"));
      if (tick) {
        await userEvent.click(
          await question.findByRole("checkbox", { name: tick }),
        );
      }
      await waitFor(() =>
        expect(
          question
            .getByRole("button", { name: "Switch it on" })
            .hasAttribute("disabled"),
        ).toBe(false),
      );
      await userEvent.click(
        question.getByRole("button", { name: "Switch it on" }),
      );
      await userEvent.click(question.getByRole("button", { name: "Not now" }));
      await userEvent.click(
        await screen.findByRole("button", { name: "Add a routine" }),
      );
      const form = within(await findDialog("Add a routine"));
      await userEvent.type(form.getByLabelText("Name"), "Weekly look");
      return form;
    }

    it("leaves what was opened since alone, and shows the note after it", async () => {
      const arrive = holdEnable();
      const form = await goOn("GitHub, Acme site");
      arrive();
      await waitFor(() => expect(routines[0].enabled).toBe(true));
      await waitFor(() =>
        expect(
          form
            .getByRole("button", { name: "Add routine" })
            .getAttribute("aria-busy"),
        ).not.toBe("true"),
      );
      expect(form.getByLabelText("Name")).toHaveProperty(
        "value",
        "Weekly look",
      );
      await userEvent.click(form.getByRole("button", { name: "Cancel" }));
      const note = await findDialog("“Report” is on");
      expect(
        within(note).getByText("It may use Acme site (github)."),
      ).toBeDefined();
    });

    it("keeps the note of one routine when another is removed", async () => {
      const arrive = holdEnable();
      routines = [off("Report"), routine("Links")];
      const readAgain = renderPage();
      await userEvent.click(await findSwitch("Report"));
      const question = within(await findDialog("Switch on “Report”?"));
      await userEvent.click(
        await question.findByRole("checkbox", { name: "GitHub, Acme site" }),
      );
      await userEvent.click(
        question.getByRole("button", { name: "Switch it on" }),
      );
      await userEvent.click(question.getByRole("button", { name: "Not now" }));
      await userEvent.click(
        await screen.findByRole("button", { name: /^Links/ }),
      );
      await findDialog("Links");
      arrive();
      await findDialog("“Report” is on");

      routines = routines.filter(({ id }) => id !== "Links");
      await readAgain();
      expect(
        await screen.findByText("“Links” was removed while you had it open"),
      ).toBeDefined();
      expect(await findDialog("“Report” is on")).toBeDefined();
    });

    it("shows the note on another tab of the page too", async () => {
      const arrive = holdEnable();
      routines = [off("Report")];
      renderPage();
      await userEvent.click(await findSwitch("Report"));
      const question = within(await findDialog("Switch on “Report”?"));
      await userEvent.click(
        await question.findByRole("checkbox", { name: "GitHub, Acme site" }),
      );
      await userEvent.click(
        question.getByRole("button", { name: "Switch it on" }),
      );
      await userEvent.click(question.getByRole("button", { name: "Not now" }));
      await userEvent.click(await screen.findByRole("tab", { name: "Limits" }));
      await waitFor(() => expect(screen.queryByRole("switch")).toBeNull());
      arrive();
      const note = within(await findDialog("“Report” is on"));
      expect(note.getByText("It may use Acme site (github).")).toBeDefined();
      await userEvent.click(note.getByRole("button", { name: "Done" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    });

    it.each([
      ["went through", 200, "“Report” is on"],
      ["was refused", 409, "That didn't work"],
    ])(
      "closes nothing else when it %s, and says so",
      async (_, status, title) => {
        const arrive = holdEnable(status);
        const form = await goOn();
        arrive();
        expect(await screen.findByText(title)).toBeDefined();
        expect(form.getByLabelText("Name")).toHaveProperty(
          "value",
          "Weekly look",
        );
      },
    );
  });

  it("drops a ticked connection that the expert may not use any more", async () => {
    routines = [off("Report", { connection_ids: ["c1"] })];
    const readAgain = renderPage();
    await userEvent.click(await findSwitch("Report"));
    const dialog = within(await findDialog("Switch on “Report”?"));
    await userEvent.click(
      await dialog.findByRole("checkbox", { name: "GitHub, Acme site" }),
    );
    server.use(
      getListTeamExpertConnectionsMockHandler({
        connections: [connection("c2", "Acme site", "GitHub")],
        permissions: MANAGER,
      }),
    );
    await readAgain();
    expect(
      await dialog.findByText(
        "Maria can't use Notion (Design wiki) any more, so it is off this list.",
      ),
    ).toBeDefined();
    await userEvent.click(dialog.getByRole("button", { name: "Switch it on" }));
    await waitFor(() =>
      expect(sent).toEqual([
        { what: "on", body: { version: "v1", connection_ids: ["c2"] } },
      ]),
    );
  });

  it("shows the new note when one went off the list and nothing was ticked", async () => {
    routines = [off("Report", { connection_ids: ["c1", "c2"] })];
    const readAgain = renderPage();
    await userEvent.click(await findSwitch("Report"));
    const dialog = within(await findDialog("Switch on “Report”?"));
    await dialog.findByRole("checkbox", { name: "Notion, Design wiki" });
    server.use(
      getListTeamExpertConnectionsMockHandler({
        connections: [connection("c2", "Acme site", "GitHub")],
        permissions: MANAGER,
      }),
    );
    await readAgain();
    await dialog.findByText(/^Maria can't use Notion \(Design wiki\)/);
    await userEvent.click(dialog.getByRole("button", { name: "Switch it on" }));
    expect(await findDialog("“Report” is on")).toBeDefined();
    expect(sent).toEqual([{ what: "on", body: { version: "v1" } }]);
  });

  describe("before the reader's time zone is known", () => {
    const failZone = () =>
      server.use(
        http.get("*/api/auth/user/timezone", () =>
          HttpResponse.json({ detail: "Down" }, { status: 500 }),
        ),
      );
    const SAYS = "Couldn't load your time zone, so no time can be set.";

    it("sets no time, and says why; the rest can be changed", async () => {
      failZone();
      routines = [routine("Links")];
      renderPage("?tab=routines&routine=Links");
      await userEvent.click(
        within(await findDialog("Links")).getByRole("button", {
          name: "Change",
        }),
      );
      const form = within(await findDialog("Change “Links”"));
      await userEvent.type(form.getByLabelText("Name"), " on the site");
      const save = form.getByRole("button", { name: "Save changes" });
      expect(save.hasAttribute("disabled")).toBe(false);
      await userEvent.click(
        form.getByRole("button", { name: "Change the time" }),
      );
      expect(await form.findByText(SAYS)).toBeDefined();
      expect(form.queryByRole("tab", { name: "Once" })).toBeNull();
      expect(save.hasAttribute("disabled")).toBe(true);

      server.use(
        getGetV1GetUserTimezoneMockHandler({ timezone: "Europe/London" }),
      );
      await userEvent.click(form.getByRole("button", { name: "Try again" }));
      expect(await form.findByRole("tab", { name: "Once" })).toBeDefined();
      await waitFor(() => expect(save.hasAttribute("disabled")).toBe(false));
    });

    it("switches no passed one on either", async () => {
      failZone();
      routines = [
        off("Launch", {
          crons: [],
          timezone: null,
          run_at: new Date("2026-06-30T05:00:00Z"),
        }),
      ];
      renderPage();
      await userEvent.click(await findSwitch("Launch"));
      const dialog = within(await findDialog("Switch on “Launch”?"));
      expect(await dialog.findByText(SAYS)).toBeDefined();
      expect(
        dialog
          .getByRole("button", { name: "Switch it on" })
          .hasAttribute("disabled"),
      ).toBe(true);
    });
  });

  describe("for somebody who has set no time zone, in New York", () => {
    let stored: string;

    /** As the server keeps it, which reads a time it is sent in UTC without one. */
    function serveUnsetZone(isSaved = true) {
      stored = "not-set";
      const resolved = Intl.DateTimeFormat().resolvedOptions();
      const browser = vi
        .spyOn(Intl.DateTimeFormat.prototype, "resolvedOptions")
        .mockReturnValue({ ...resolved, timeZone: "America/New_York" });
      onTestFinished(() => browser.mockRestore());
      server.use(
        http.get("*/api/auth/user/timezone", () =>
          HttpResponse.json({ timezone: stored }),
        ),
        http.post("*/api/auth/user/timezone", async ({ request }) => {
          if (!isSaved) {
            return HttpResponse.json({ detail: "Down" }, { status: 500 });
          }
          ({ timezone: stored } = (await request.json()) as {
            timezone: string;
          });
          return HttpResponse.json({ timezone: stored });
        }),
        http.post(ROUTINES_URL, async ({ request }) => {
          const wanted = await read(request);
          sent.push({ what: "add", body: wanted });
          const timezone = stored === "not-set" ? "UTC" : stored;
          const added = off("New", { ...wanted, id: "new", timezone });
          routines = [...routines, added];
          return HttpResponse.json(added);
        }),
      );
    }

    async function openAdding() {
      renderPage();
      await userEvent.click(
        await screen.findByRole("button", { name: "Add a routine" }),
      );
      const form = within(await findDialog("Add a routine"));
      await userEvent.type(form.getByLabelText("Name"), "Weekly look");
      await userEvent.type(
        form.getByLabelText("What should Maria do?"),
        "Read the site.",
      );
      return form;
    }

    it("means 9:00 by the clock they see", async () => {
      serveUnsetZone();
      const form = await openAdding();
      expect(
        await form.findByText(
          /^Times are in your time zone, America\/New_York\./,
        ),
      ).toBeDefined();
      const add = form.getByRole("button", { name: "Add routine" });
      await waitFor(() => expect(add.hasAttribute("disabled")).toBe(false));
      await userEvent.click(add);
      await findDialog("Switch on “Weekly look”?");
      expect(routines).toMatchObject([
        { crons: ["0 9 * * *"], timezone: "America/New_York" },
      ]);
    });

    it("takes no time when that can't be saved", async () => {
      serveUnsetZone(false);
      const form = await openAdding();
      expect(
        await form.findByText(
          "Couldn't load your time zone, so no time can be set.",
        ),
      ).toBeDefined();
      expect(
        form
          .getByRole("button", { name: "Add routine" })
          .hasAttribute("disabled"),
      ).toBe(true);
    });

    it("leaves their profile alone until they set a time", async () => {
      serveUnsetZone();
      routines = [routine("Links")];
      renderPage("?tab=routines&routine=Links");
      await userEvent.click(
        within(await findDialog("Links")).getByRole("button", {
          name: "Change",
        }),
      );
      const form = within(await findDialog("Change “Links”"));
      await userEvent.type(form.getByLabelText("Name"), " check");
      await userEvent.click(form.getByRole("button", { name: "Save changes" }));
      await waitFor(() => expect(sent).toHaveLength(1));
      expect(stored).toBe("not-set");
    });
  });

  it("keeps the time that was picked while the other kind is looked at", async () => {
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Add a routine" }),
    );
    const form = within(await findDialog("Add a routine"));
    await userEvent.type(form.getByLabelText("Name"), "Weekly look");
    await userEvent.type(
      form.getByLabelText("What should Maria do?"),
      "Read the site.",
    );
    await form.findByRole("tab", { name: "Once" });
    await pickHour("5");
    await userEvent.click(form.getByRole("tab", { name: "Once" }));
    await form.findByLabelText("Day and time");
    await userEvent.click(form.getByRole("tab", { name: "Repeats" }));
    expect(document.getElementById("time-hour")?.textContent).toBe("5");
    await userEvent.click(form.getByRole("button", { name: "Add routine" }));
    await waitFor(() =>
      expect(sent).toMatchObject([{ body: { crons: ["0 5 * * *"] } }]),
    );
  });

  it("begins with the kind of time the routine has by now", async () => {
    routines = [routine("Links")];
    const readAgain = renderPage("?tab=routines&routine=Links");
    await userEvent.click(
      within(await findDialog("Links")).getByRole("button", { name: "Change" }),
    );
    const form = within(await findDialog("Change “Links”"));
    put("Links", {
      crons: [],
      timezone: null,
      run_at: new Date(Date.now() + 30 * 86_400_000),
      version: "v2",
    });
    await readAgain();
    await form.findByText(/^Once, on/);
    await userEvent.click(
      form.getByRole("button", { name: "Change the time" }),
    );
    expect(
      (await form.findByRole("tab", { name: "Once" })).getAttribute(
        "aria-selected",
      ),
    ).toBe("true");
    // Nothing was changed yet.
    expect(
      form
        .getByRole("button", { name: "Save changes" })
        .hasAttribute("disabled"),
    ).toBe(true);
  });

  it.each([
    ["Add a routine", "Add routine", null],
    ["Switch on “Report”?", "Switch it on", "Report"],
  ])(
    "stops “%s” when the plan stops while it is open",
    async (title, button, pressed) => {
      routines = [off("Report")];
      const readAgain = renderPage();
      await userEvent.click(
        pressed
          ? await findSwitch(pressed)
          : await screen.findByRole("button", { name: title }),
      );
      const dialog = within(await findDialog(title));
      if (!pressed) {
        await userEvent.type(dialog.getByLabelText("Name"), "Weekly look");
        await userEvent.type(
          dialog.getByLabelText("What should Maria do?"),
          "Read the site.",
        );
      }
      const go = dialog.getByRole("button", { name: button });
      await waitFor(() => expect(go.hasAttribute("disabled")).toBe(false));
      work.offReason = "Read-only until Acme's plan is renewed";
      routines = [...routines, off("Another")];
      await readAgain();
      await waitFor(() =>
        expect(
          dialog.getByRole("button", { name: button }).hasAttribute("disabled"),
        ).toBe(true),
      );
    },
  );

  it("opens on the time a single run has, and takes none that has passed", async () => {
    vi.useFakeTimers({
      toFake: ["Date"],
      now: new Date("2027-07-10T12:00:00Z"),
    });
    onTestFinished(() => void vi.useRealTimers());
    routines = [
      routine("Launch", {
        crons: [],
        timezone: null,
        run_at: new Date("2027-07-15T08:30:00Z"),
      }),
    ];
    renderPage("?tab=routines&routine=Launch");
    await userEvent.click(
      within(await findDialog("Launch")).getByRole("button", {
        name: "Change",
      }),
    );
    const form = within(await findDialog("Change “Launch”"));
    await userEvent.click(
      form.getByRole("button", { name: "Change the time" }),
    );
    const field = await form.findByLabelText("Day and time");
    expect(field.textContent).toMatch(/Jul 15, 2027 9:30\sAM/);
    const save = form.getByRole("button", { name: "Save changes" });
    expect(save.hasAttribute("disabled")).toBe(true);

    await userEvent.click(field);
    await userEvent.click(
      await screen.findByRole("button", { name: "Thursday, July 1st, 2027" }),
    );
    expect(
      await form.findByText("That time has already passed. Give a future one."),
    ).toBeDefined();
    expect(save.hasAttribute("disabled")).toBe(true);

    await userEvent.click(field);
    await userEvent.click(
      await screen.findByRole("button", { name: "Friday, July 16th, 2027" }),
    );
    await waitFor(() => expect(save.hasAttribute("disabled")).toBe(false));
    await userEvent.click(save);
    await waitFor(() =>
      expect(sent).toEqual([
        {
          what: "change",
          body: { version: "v1", run_at: "2027-07-16T08:30:00.000Z" },
        },
      ]),
    );
  });

  it("has no heading over nothing where the server sends no note", async () => {
    routines = [off("Report", { notice: null })];
    renderPage();
    await userEvent.click(await findSwitch("Report"));
    const dialog = within(await findDialog("Switch on “Report”?"));
    expect(dialog.getByText("What it may use")).toBeDefined();
    expect(dialog.queryByText("What you take on")).toBeNull();
  });

  it("takes no time that the clocks leave out", async () => {
    vi.useFakeTimers({
      toFake: ["Date"],
      now: new Date("2027-03-22T12:00:00Z"),
    });
    onTestFinished(() => void vi.useRealTimers());
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "Add a routine" }),
    );
    const form = within(await findDialog("Add a routine"));
    await userEvent.type(form.getByLabelText("Name"), "Launch");
    await userEvent.type(
      form.getByLabelText("What should Maria do?"),
      "Read the site.",
    );
    await userEvent.click(form.getByRole("tab", { name: "Once" }));
    await userEvent.click(form.getByLabelText("Day and time"));
    await userEvent.click(
      await screen.findByRole("button", { name: "Sunday, March 28th, 2027" }),
    );
    await userEvent.click(form.getByLabelText("Day and time"));
    fireEvent.change(await screen.findByLabelText("Time"), {
      target: { value: "01:30" },
    });
    // Nothing is wrong yet while it is being picked.
    await userEvent.keyboard("{Escape}");
    expect(
      await form.findByText(
        "There is no 1:30 AM on Sun, Mar 28: the clocks go forward then. Pick another time.",
      ),
    ).toBeDefined();
    const field = document.getElementById("routine-once");
    expect(field?.getAttribute("aria-invalid")).toBe("true");
    expect(
      document.getElementById(field?.getAttribute("aria-describedby") ?? "")
        ?.textContent,
    ).toMatch(/^There is no 1:30 AM/);
    const add = form.getByRole("button", { name: "Add routine" });
    expect(add.hasAttribute("disabled")).toBe(true);
    await userEvent.click(form.getByLabelText(/^Day and time/));
    fireEvent.change(await screen.findByLabelText("Time"), {
      target: { value: "02:30" },
    });
    await waitFor(() => expect(add.hasAttribute("disabled")).toBe(false));
  });

  it("switches one off instead of removing it for good", async () => {
    routines = [routine("Posts check", { from_roster: true })];
    renderPage("?tab=routines&routine=Posts%20check");
    await userEvent.click(
      within(await findDialog("Posts check")).getByRole("button", {
        name: "Remove",
      }),
    );
    const dialog = await findDialog("Remove “Posts check”?");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Switch it off instead" }),
    );
    expect(await screen.findByText("“Posts check” is off")).toBeDefined();
    expect(sent).toEqual([{ what: "off", body: {} }]);
  });

  it("holds only the switch of the routine that a request is about", async () => {
    let arrive = () => {};
    const isHeld = new Promise<void>((resolve) => {
      arrive = resolve;
    });
    onTestFinished(() => arrive());
    server.use(
      http.post(`${ROUTINES_URL}/:id/disable`, async ({ params }) => {
        await isHeld;
        return HttpResponse.json(put(params.id, { enabled: false }));
      }),
    );
    routines = [routine("Posts check"), routine("Links")];
    renderPage();
    const posts = await findSwitch("Posts check");
    const links = await findSwitch("Links");
    await userEvent.click(posts);
    await waitFor(() => expect(posts.hasAttribute("disabled")).toBe(true));
    expect(links.hasAttribute("disabled")).toBe(false);
    await userEvent.click(screen.getByRole("button", { name: /^Posts check/ }));
    const sheet = within(await findDialog("Posts check"));
    for (const name of ["Change", "Remove"]) {
      expect(sheet.getByRole("button", { name }).hasAttribute("disabled")).toBe(
        true,
      );
    }
    arrive();
    await waitFor(() => expect(posts.hasAttribute("disabled")).toBe(false));
  });

  it("keeps both answers when two are switched and the list can't be read again", async () => {
    let arrive = () => {};
    const isHeld = new Promise<void>((resolve) => {
      arrive = resolve;
    });
    onTestFinished(() => arrive());
    routines = [routine("Posts check"), routine("Links")];
    renderPage();
    const switches = [
      await findSwitch("Posts check"),
      await findSwitch("Links"),
    ];
    server.use(
      http.post(`${ROUTINES_URL}/:id/disable`, async ({ params }) => {
        await isHeld;
        return HttpResponse.json(
          put(params.id, {
            enabled: false,
            responsible_user_id: null,
            version: "v2",
          }),
        );
      }),
      http.get(ROUTINES_URL, () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    for (const one of switches) await userEvent.click(one);
    arrive();
    for (const one of switches) {
      await waitFor(() =>
        expect(one.getAttribute("aria-checked")).toBe("false"),
      );
    }
  });

  it("has no empty list where the server sends no note", async () => {
    routines = [
      routine("Links", { responsible_user_id: "nadia", notice: null }),
    ];
    renderPage("?tab=routines&routine=Links");
    await userEvent.click(
      within(await findDialog("Links")).getByRole("button", { name: "Change" }),
    );
    const form = within(await findDialog("Change “Links”"));
    await userEvent.type(
      form.getByLabelText("What should Maria do?"),
      " And the blog.",
    );
    expect(
      await form.findByText("Saving makes you responsible for it."),
    ).toBeDefined();
    expect(form.queryByText(/^This is for how it is now/)).toBeNull();
    expect(form.queryByRole("list")).toBeNull();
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
    expect(screen.queryByRole("switch", { name: "Posts check" })).toBeNull();
    expect(await findSwitch("Two")).toBeDefined();
  });

  describe("when a colleague changes the routine before it is removed", () => {
    async function openRemove(over: Partial<TeamExpertRoutine> = {}) {
      routines = [routine("Links", over), routine("Two")];
      const readAgain = renderPage("?tab=routines&routine=Links");
      await userEvent.click(
        within(await findDialog("Links")).getByRole("button", {
          name: "Remove",
        }),
      );
      const dialog = within(await findDialog("Remove “Links”?"));
      return {
        readAgain,
        dialog,
        remove: async () => {
          const button = dialog.getByRole("button", { name: "Remove" });
          await waitFor(() =>
            expect(button.hasAttribute("disabled")).toBe(false),
          );
          await userEvent.click(button);
        },
      };
    }
    const LINE = "It has changed since you opened this. Here is how it is now.";

    it("shows it as it is now, and removes just that with the next press", async () => {
      const { dialog, remove } = await openRemove();
      expect(dialog.queryByText(LINE)).toBeNull();
      put("Links", {
        title: "Broken links",
        prompt: "Only the blog.",
        responsible_user_id: "nadia",
        version: "v2",
      });
      await remove();
      const line = await dialog.findByText(LINE);
      await waitFor(() =>
        expect(document.activeElement?.contains(line)).toBe(true),
      );
      expect(await findDialog("Remove “Broken links”?")).toBeDefined();
      expect(dialog.getByText("Broken links")).toBeDefined();
      expect(dialog.getByText(/is responsible$/)).toBeDefined();
      expect(dialog.getByText("On")).toBeDefined();
      expect(dialog.getByText("Only the blog.")).toBeDefined();
      expect(sent).toEqual([]);

      // Another change starts it anew.
      put("Links", { crons: ["0 16 * * 5"], version: "v3" });
      await remove();
      expect(await dialog.findByText(/^Fridays at 4:00 PM/)).toBeDefined();
      expect(sent).toEqual([]);

      await remove();
      expect(
        await screen.findByText("“Broken links” was removed"),
      ).toBeDefined();
      expect(sent).toEqual([{ what: "remove", body: { version: "v3" } }]);
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    });

    it("keeps the first press back also when only its switch has changed", async () => {
      const { readAgain, dialog, remove } = await openRemove();
      // The version says nothing about that.
      put("Links", { enabled: false });
      await readAgain();
      const line = await dialog.findByText(LINE);
      expect(dialog.getByText("Off")).toBeDefined();
      expect(dialog.queryByText("What it does")).toBeNull();
      await remove();
      // The press has led to the line, and to nothing else.
      await waitFor(() =>
        expect(document.activeElement?.contains(line)).toBe(true),
      );
      expect(sent).toEqual([]);
      await remove();
      expect(await screen.findByText("“Links” was removed")).toBeDefined();
      expect(sent).toEqual([{ what: "remove", body: { version: "v1" } }]);
    });

    it("doesn't tell them of their own removal when the page sees it first", async () => {
      let arrive = () => {};
      const isHeld = new Promise<void>((resolve) => {
        arrive = resolve;
      });
      onTestFinished(() => arrive());
      const { readAgain, remove } = await openRemove();
      server.use(
        http.delete(`${ROUTINES_URL}/:id`, async () => {
          routines = routines.slice(1);
          await isHeld;
          return new HttpResponse(null, { status: 204 });
        }),
      );
      await remove();
      await waitFor(() => expect(routines).toHaveLength(1));
      await readAgain();
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      expect(screen.queryByText(/was removed/)).toBeNull();
      arrive();
      expect(await screen.findByText("“Links” was removed")).toBeDefined();
    });

    it("is as they wanted it when it is gone already", async () => {
      const { remove } = await openRemove();
      routines = routines.slice(1);
      await remove();
      expect(await screen.findByText("“Links” was removed")).toBeDefined();
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      expect(screen.queryByText("That didn't work")).toBeNull();
      expect(screen.queryByText(/while you had it open/)).toBeNull();
    });
  });

  describe.each([
    { server: "today's server", isInVersion: false },
    { server: "one whose version says whether it is on", isInVersion: true },
  ])("with $server", ({ isInVersion }) => {
    const LINE = "It has changed since you opened this. Here is how it is now.";
    const v1 = (state: string) => (isInVersion ? `v1-${state}` : "v1");

    async function openFromSheet(what: string) {
      const sheet = within(await findDialog("Links"));
      const button = sheet.getByRole("button", { name: what });
      await waitFor(() => expect(button.hasAttribute("disabled")).toBe(false));
      await userEvent.click(button);
      return within(await findDialog(`${what} “Links”${END[what]}`));
    }
    const END: Record<string, string> = { Change: "", Remove: "?" };
    let readAgain: () => Promise<void>;
    async function openSwitchOn() {
      routines = [off("Report", { connection_ids: ["c1"] })];
      readAgain = renderPage();
      await userEvent.click(await findSwitch("Report"));
      const dialog = within(await findDialog("Switch on “Report”?"));
      await dialog.findByRole("checkbox", { name: "GitHub, Acme site" });
      return {
        dialog,
        press: async (name: string) => {
          const button = dialog.getByRole("button", { name });
          await waitFor(() =>
            expect(button.hasAttribute("disabled")).toBe(false),
          );
          await userEvent.click(button);
        },
      };
    }
    /** Today only the list tells; the other server refuses too. */
    const learn = (readAgain: () => Promise<void>) =>
      isInVersion ? Promise.resolve() : readAgain();

    beforeEach(() => {
      isSwitchInVersion = isInVersion;
    });

    it("says in the form that a colleague has only switched it on", async () => {
      routines = [off("Links")];
      const readAgain = renderPage("?tab=routines&routine=Links");
      const form = await openFromSheet("Change");
      await userEvent.type(
        form.getByLabelText("What should Maria do?"),
        " Twice.",
      );
      put("Links", { enabled: true, responsible_user_id: "nadia" });
      await learn(readAgain);
      const save = form.getByRole("button", { name: "Save changes" });
      await userEvent.click(save);
      expect(await form.findByText(LINE)).toBeDefined();
      expect(form.getByText("On")).toBeDefined();
      expect(form.getByText(/is responsible$/)).toBeDefined();
      expect(sent).toEqual([]);

      await waitFor(() => expect(save.hasAttribute("disabled")).toBe(false));
      await userEvent.click(save);
      await waitFor(() =>
        expect(sent).toEqual([
          {
            what: "change",
            body: { version: v1("on"), prompt: "Do the links. Twice." },
          },
        ]),
      );
    });

    it("says before removing that a colleague has only switched it off", async () => {
      routines = [routine("Links")];
      const readAgain = renderPage("?tab=routines&routine=Links");
      const dialog = await openFromSheet("Remove");
      put("Links", { enabled: false, responsible_user_id: null });
      await learn(readAgain);
      const remove = dialog.getByRole("button", { name: "Remove" });
      await userEvent.click(remove);
      expect(await dialog.findByText(LINE)).toBeDefined();
      expect(dialog.getByText("Off")).toBeDefined();
      expect(sent).toEqual([]);

      await waitFor(() => expect(remove.hasAttribute("disabled")).toBe(false));
      await userEvent.click(remove);
      expect(await screen.findByText("“Links” was removed")).toBeDefined();
      expect(sent).toEqual([{ what: "remove", body: { version: v1("off") } }]);
    });

    it("takes it over from a colleague who was faster", async () => {
      const shownLines: (string | null)[] = [];
      HTMLElement.prototype.scrollIntoView = function (this: Element) {
        shownLines.push(this.textContent);
      };
      onTestFinished(() => {
        Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
      });
      const { dialog, press } = await openSwitchOn();
      await userEvent.click(
        dialog.getByRole("checkbox", { name: "GitHub, Acme site" }),
      );
      put("Report", { enabled: true, responsible_user_id: "nadia" });
      if (isInVersion) await press("Switch it on");
      else await readAgain();
      expect(await findDialog("Take over “Report”?")).toBeDefined();
      expect(await dialog.findByText(LINE)).toBeDefined();
      // The press was at the foot, and the line is at the top.
      await waitFor(() =>
        expect(shownLines).toEqual(isInVersion ? [LINE] : []),
      );
      expect(dialog.getByText("On")).toBeDefined();
      expect(dialog.getByText(/is responsible$/)).toBeDefined();
      expect(dialog.queryByRole("button", { name: "Switch it on" })).toBeNull();
      expect(sent).toEqual([]);

      await press("Take it over");
      await waitFor(() =>
        expect(sent).toEqual([
          {
            what: "on",
            body: { version: v1("on"), connection_ids: ["c1", "c2"] },
          },
        ]),
      );
    });

    it("leaves nothing to do once they have switched it on elsewhere", async () => {
      const { dialog, press } = await openSwitchOn();
      put("Report", { enabled: true, responsible_user_id: "user-lee" });
      if (isInVersion) await press("Switch it on");
      else await readAgain();
      expect(
        await dialog.findByText("You're responsible", { exact: false }),
      ).toBeDefined();
      await waitFor(() =>
        expect(dialog.queryByText("What you take on")).toBeNull(),
      );
      expect(await findDialog("“Report” is on")).toBeDefined();
      for (const name of ["Switch it on", "Take it over", "Not now"]) {
        expect(dialog.queryByRole("button", { name })).toBeNull();
      }
      const [close] = dialog
        .getAllByRole("button", { name: "Close" })
        .toReversed();
      await userEvent.click(close);
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      expect(sent).toEqual([]);
    });

    it.each(["", ", also when the list can't be read again"])(
      "holds back nothing after they switched it themselves%s",
      async (unread) => {
        routines = [routine("Links")];
        renderPage("?tab=routines&routine=Links");
        const sheet = within(await findDialog("Links"));
        if (unread) {
          server.use(
            http.get(ROUTINES_URL, () =>
              HttpResponse.json({ detail: "Down" }, { status: 500 }),
            ),
          );
        }
        await userEvent.click(sheet.getByRole("switch"));
        expect(await screen.findByText("“Links” is off")).toBeDefined();

        const form = await openFromSheet("Change");
        await userEvent.type(form.getByLabelText("Name"), " check");
        expect(form.queryByText(LINE)).toBeNull();
        await userEvent.click(
          form.getByRole("button", { name: "Save changes" }),
        );
        expect(await screen.findByText("Saved")).toBeDefined();
        expect(sent).toEqual([
          { what: "off", body: {} },
          {
            what: "change",
            body: { version: v1("off"), title: "Links check" },
          },
        ]);

        const renamed = within(await findDialog("Links check"));
        await userEvent.click(renamed.getByRole("button", { name: "Remove" }));
        const dialog = within(await findDialog("Remove “Links check”?"));
        await userEvent.click(dialog.getByRole("button", { name: "Remove" }));
        expect(
          await screen.findByText("“Links check” was removed"),
        ).toBeDefined();
        expect(sent).toHaveLength(3);
      },
    );
  });

  it.each(["Remove “Links”?", "Links"])(
    "closes “%s” when the routine is removed meanwhile, and says so once",
    async (name) => {
      routines = [routine("Links"), routine("Two")];
      const readAgain = renderPage("?tab=routines&routine=Links");
      const sheet = await findDialog("Links");
      if (name !== "Links") {
        await userEvent.click(
          within(sheet).getByRole("button", { name: "Remove" }),
        );
        await findDialog(name);
      }
      routines = routines.slice(1);
      await readAgain();
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      await screen.findByText(/was removed/);
      expect(
        screen
          .getAllByText(/was removed/)
          .map(({ textContent }) => textContent),
      ).toEqual(["“Links” was removed while you had it open"]);
    },
  );

  it("says so when one that was removed is switched on", async () => {
    routines = [off("Report"), routine("Two")];
    renderPage();
    await userEvent.click(await findSwitch("Report"));
    const dialog = within(await findDialog("Switch on “Report”?"));
    const button = dialog.getByRole("button", { name: "Switch it on" });
    await waitFor(() => expect(button.hasAttribute("disabled")).toBe(false));
    routines = routines.slice(1);
    await userEvent.click(button);
    expect(
      await screen.findByText("“Report” was removed while you had it open"),
    ).toBeDefined();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(screen.queryByText("That didn't work")).toBeNull();
  });

  it("says so when one that was removed is switched off in its row", async () => {
    routines = [routine("Links"), routine("Two")];
    renderPage();
    const links = await findSwitch("Links");
    routines = routines.slice(1);
    await userEvent.click(links);
    expect(await screen.findByText("“Links” was removed")).toBeDefined();
    expect(screen.queryByText("That didn't work")).toBeNull();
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
