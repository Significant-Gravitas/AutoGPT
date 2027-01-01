import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { SignInScopes } from "@/app/api/__generated__/models/signInScopes";
import { GOOGLE_SERVICES } from "@/lib/google-access";
import { server } from "@/mocks/mock-server";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL } from "../../__tests__/fixtures";
import {
  GOOGLE,
  READS,
  STRIPE,
  connection,
  renderExpertsTab,
  servePlanStopped,
  serveTeamExperts,
  teamExpert,
} from "./experts";
import { ELENA, GRACE, NADIA, serveTeam, signInAs, signOut } from "./place";

const toastSpy = vi.hoisted(() => vi.fn(() => ({ dismiss: vi.fn() })));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: toastSpy,
}));

vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
  openOAuthPopup: vi.fn(() => ({
    promise: Promise.resolve({ code: "a-code", state: "a-state" }),
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  })),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ teamId: "team-design" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/teams/team-design",
  useSearchParams: () => new URLSearchParams(),
}));

const [GMAIL, DRIVE, CALENDAR] = GOOGLE_SERVICES.map(({ scopes }) => [
  ...scopes,
]);
const [READ_MAIL, SEND_MAIL, CHANGE_MAIL] = GMAIL;
// So that no product is missing as a whole.
const OTHER_PART = (has: string[]) =>
  has.includes(READ_MAIL) ? CALENDAR[0] : CHANGE_MAIL;
const ALL = [...GMAIL, ...DRIVE, ...CALENDAR];
const RUN_BY_ME = { ...DESIGN, is_team_admin: true };

type Work = SignInScopes["work_there"];

function ask(provider: string, scopes: string[], work: Work): SignInScopes {
  return { provider, scopes: ["openid", ...scopes], work_there: work };
}

function workflow(name: string, scopes: string[] | null): ExpertWorkflowRef {
  return {
    id: name,
    store_listing_version_id: null,
    library_agent_id: null,
    graph_id: null,
    name,
    description: null,
    integration_providers: ["google"],
    integration_scopes: scopes && { google: scopes },
  };
}

function google(scopes: string[] | null, fields = {}): SharedCredentialMeta {
  return { ...GOOGLE, scopes, ...fields };
}

const NAMES: Record<string, string> = {
  google: "Google",
  github: "GitHub",
  linear: "Linear",
  reddit: "Reddit",
  todoist: "Todoist",
};

function openTab(
  served: Parameters<typeof serveTeamExperts>[0],
  team = RUN_BY_ME,
) {
  serveTeam({ team });
  const switched = serveTeamExperts(served);
  server.use(
    getGetV1ListProvidersMockHandler(
      Object.keys(NAMES).map((name) => ({
        name,
        service: name,
        description: "",
        supported_auth_types: ["oauth2" as const],
      })),
    ),
    getGetV2ListWorkspacesMockHandler([GENERAL, team]),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
  );
  renderExpertsTab();
  return switched;
}

async function openForm(provider: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: "Connect for Design" }),
  );
  const dialog = within(await screen.findByRole("dialog"));
  await userEvent.click(
    await dialog.findByRole("button", {
      name: new RegExp(`^${NAMES[provider]}`),
    }),
  );
  return dialog;
}

/** The scopes each sign-in is begun with. */
function serveSignIn(made: Partial<SharedCredentialMeta> = {}) {
  const asked: (string[] | null)[] = [];
  const connected = { ...GOOGLE, id: "new-1", ...made };
  let isMade = false;
  server.use(
    http.get("*/api/integrations/:provider/login", ({ request }) => {
      const scopes = new URL(request.url).searchParams.get("scopes");
      asked.push(scopes?.split(",") ?? null);
      return HttpResponse.json({
        login_url: "https://service.test/sign-in",
        state_token: "a-state",
      });
    }),
    http.post("*/api/integrations/:provider/callback", () => {
      isMade = true;
      return HttpResponse.json({ ...connected, made_new: true });
    }),
    http.get("*/api/integrations/credentials", () =>
      HttpResponse.json(isMade ? [connected] : []),
    ),
    http.post("*/api/integrations/credentials/:id/give", () =>
      HttpResponse.json({ given: true, credential: connected }),
    ),
  );
  return asked;
}

describe("What a sign-in for a team asks for", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  it.each<[string, SignInScopes, string | null]>([
    [
      "what the team's work needs",
      ask("google", [READ_MAIL, ...CALENDAR], "needs_these"),
      "Google will ask you to allow Gmail and Calendar, which Design's workflows need. You choose there.",
    ],
    [
      "everything, while nothing uses it",
      ask("google", ALL, "uses_none"),
      "Google will ask you to allow Gmail, Drive and Calendar. You choose there.",
    ],
    [
      "everything, when not all could be read",
      ask("google", ALL, "not_all_read"),
      "Google will ask you to allow Gmail, Drive and Calendar. You choose there.",
    ],
    [
      "GitHub, which has one size",
      ask("github", ["repo", "notifications"], "uses_none"),
      "GitHub will ask for all of that account's repositories, to read and change. It offers no smaller choice.",
    ],
    [
      "GitHub without repositories",
      ask("github", ["read:user"], "needs_these"),
      null,
    ],
    [
      "Linear to read",
      ask("linear", ["read"], "needs_these"),
      "Linear will ask to read everything that account can open. It offers no smaller choice.",
    ],
    [
      "Linear for all of it",
      ask("linear", ["read", "issues:create", "comments:create"], "uses_none"),
      "Linear will ask to read everything that account can open, and to create issues and comments there. It offers no smaller choice.",
    ],
    [
      "Linear without reading",
      ask("linear", ["issues:create"], "needs_these"),
      "Linear will ask to create issues with that account. It offers no smaller choice.",
    ],
    [
      "Reddit with moderation",
      ask("reddit", ["read", "modposts", "modmail"], "needs_these"),
      "Reddit will ask to manage the communities that account moderates: their posts and moderator mail. It offers no smaller choice.",
    ],
    ["Reddit without it", ask("reddit", ["read"], "needs_these"), null],
    ["another service", ask("todoist", ["data:read"], "needs_these"), null],
  ])("says before the window opens: %s", async (_, wanted, sentence) => {
    openTab({ connections: [STRIPE], asks: [wanted] });
    const asked = serveSignIn({ provider: wanted.provider });
    const dialog = await openForm(wanted.provider);
    const button = await dialog.findByRole("button", {
      name: "Sign in for Design",
    });
    await waitFor(() => expect(button).toHaveProperty("disabled", false));
    if (sentence) expect(dialog.getByText(sentence)).toBeDefined();
    else expect(dialog.queryByText(/will ask/)).toBeNull();

    await userEvent.click(button);
    await waitFor(() => expect(asked).toEqual([wanted.scopes]));
  });

  it("asks for no more than the service's default for oneself", async () => {
    openTab({
      connections: [STRIPE],
      asks: [ask("google", ALL, "uses_none")],
    });
    const asked = serveSignIn();
    const dialog = await openForm("google");
    await dialog.findByText(/^Google will ask/);
    await userEvent.click(dialog.getByRole("button", { name: "Change" }));
    await userEvent.click(dialog.getByRole("radio", { name: /^Just you/ }));
    expect(dialog.queryByText(/^Google will ask/)).toBeNull();
    await userEvent.click(
      dialog.getByRole("button", { name: "Continue with Google" }),
    );
    await waitFor(() => expect(asked).toEqual([null]));
  });

  it("names the organization when it is for all of it", async () => {
    signInAs(ELENA);
    const places: (string | null)[] = [];
    openTab({ connections: [STRIPE] }, { ...DESIGN, is_team_admin: false });
    server.use(
      http.get(
        "*/api/integrations/shared-credentials/sign-in-scopes",
        ({ request }) => {
          const teamID = new URL(request.url).searchParams.get("team_id");
          places.push(teamID);
          return HttpResponse.json([
            ask("google", teamID ? DRIVE : CALENDAR, "needs_these"),
          ]);
        },
      ),
    );
    const dialog = await openForm("google");
    await dialog.findByText(/allow Drive, which Design's workflows need/);
    await userEvent.click(dialog.getByRole("button", { name: "Change" }));
    await userEvent.click(dialog.getByRole("radio", { name: /^Acme/ }));
    expect(
      await dialog.findByText(
        "Google will ask you to allow Calendar, which Acme's workflows need. You choose there.",
      ),
    ).toBeDefined();
    expect(places).toEqual([DESIGN.id, null]);
  });

  it("begins no sign-in while it can't tell what to ask for", async () => {
    openTab({ connections: [STRIPE] });
    let reads = 0;
    server.use(
      http.get("*/api/integrations/shared-credentials/sign-in-scopes", () => {
        reads += 1;
        return reads < 3
          ? HttpResponse.json({ detail: "Down" }, { status: 400 })
          : HttpResponse.json([ask("google", DRIVE, "needs_these")]);
      }),
    );
    const asked = serveSignIn();
    const dialog = await openForm("google");
    const button = await dialog.findByRole("button", {
      name: "Sign in for Design",
    });
    await waitFor(() => expect(button).toHaveProperty("disabled", false));
    await userEvent.click(button);
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "We couldn't start the sign-in, so nothing was connected",
          description: "Please try again.",
        }),
      ),
    );
    // Once it can, it says so first.
    await userEvent.click(button);
    expect(
      await dialog.findByText(/^Google will ask you to allow/),
    ).toBeDefined();
    expect(asked).toEqual([]);
    await userEvent.click(button);
    await waitFor(() => expect(asked).toEqual([["openid", ...DRIVE]]));
  });
});

describe("A sign-in to Google that left something out", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  const expertWith = (...workflows: ExpertWorkflowRef[]) =>
    teamExpert("Quinn", { workflows });

  async function openSheet(line: string | RegExp) {
    const quinn = within(
      await screen.findByRole("listitem", { name: "Quinn" }),
    );
    await userEvent.click(await quinn.findByRole("button", { name: line }));
    return within(await screen.findByRole("dialog"));
  }

  it.each([
    [ALL, "Signs in as design@acme.test · no expert uses it"],
    [
      [READ_MAIL, ...DRIVE],
      "Signs in as design@acme.test · without Calendar · no expert uses it",
    ],
    [
      GMAIL,
      "Signs in as design@acme.test · without Drive and Calendar · no expert uses it",
    ],
    [
      ["openid"],
      "Signs in as design@acme.test · without Gmail, Drive and Calendar · no expert uses it",
    ],
    [null, "Signs in as design@acme.test · no expert uses it"],
  ])("says so under its name (%#)", async (scopes, line) => {
    openTab({ experts: [], connections: [google(scopes)] });
    const row = within(await screen.findByRole("listitem", { name: "Google" }));
    expect(await row.findByText(line)).toBeDefined();
  });

  it("says what the expert still needs, and offers no button for it", async () => {
    const quinn = expertWith(
      workflow("Month-end pack", CALENDAR),
      workflow("Inbox digest", [READ_MAIL]),
    );
    openTab({
      experts: [quinn],
      connections: [google(GMAIL)],
      uses: { [quinn.id]: [GOOGLE.id] },
    });
    const sheet = await openSheet(/Needs Google Calendar$/);
    const block = within(
      await sheet.findByRole("region", { name: "Google Calendar" }),
    );
    expect(block.getByText("Quinn needs it")).toBeDefined();
    expect(
      block.getByText(
        "Design's Google is connected without Calendar. Month-end pack waits for it.",
      ),
    ).toBeDefined();
    expect(
      block.getByText(
        "It can't be added to this connection yet. For now, connect another Google account for Design and allow everything Google asks for.",
      ),
    ).toBeDefined();
    expect(block.queryByRole("button")).toBeNull();
  });

  it("names several at once, and what is only partly there", async () => {
    const quinn = expertWith(
      workflow("Month-end pack", [SEND_MAIL, ...DRIVE, ...CALENDAR]),
    );
    openTab({
      experts: [quinn],
      connections: [google([READ_MAIL])],
      uses: { [quinn.id]: [GOOGLE.id] },
    });
    const sheet = await openSheet(
      /Needs Google Drive, Google Calendar and sending in Gmail$/,
    );
    expect(await sheet.findByText("Quinn needs them")).toBeDefined();
    expect(
      sheet.getByText(
        "They can't be added to this connection yet. For now, connect another Google account for Design and allow everything Google asks for.",
      ),
    ).toBeDefined();
  });

  it.each([
    [[SEND_MAIL], [READ_MAIL], "sending in Gmail"],
    [
      GMAIL,
      [READ_MAIL],
      "sending, drafting, labelling and listing labels in Gmail",
    ],
    [CALENDAR, [CALENDAR[1]], "changing events in Calendar"],
  ])("says what is missing by what it does (%#)", async (needs, has, what) => {
    const quinn = expertWith(workflow("Month-end pack", needs));
    openTab({
      experts: [quinn],
      connections: [google([...has, ...DRIVE, OTHER_PART(has)])],
      uses: { [quinn.id]: [GOOGLE.id] },
    });
    const list = await screen.findByRole("listitem", { name: "Google" });
    expect(list.textContent).toContain(
      `Signs in as design@acme.test · without ${what} · Quinn uses it`,
    );
    const sheet = await openSheet(new RegExp(`Needs ${what}$`));
    const block = within(
      await sheet.findByRole("region", {
        name: what[0].toUpperCase() + what.slice(1),
      }),
    );
    expect(
      block.getByText(
        `Design's Google is connected without ${what}. Month-end pack waits for it.`,
      ),
    ).toBeDefined();
    expect(
      block.getByText(
        "It can't be added to this connection yet. For now, connect another Google account for Design and allow everything Google asks for.",
      ),
    ).toBeDefined();
  });

  // A run takes one connection, and looks for each permission by its name.
  describe("with two Google accounts", () => {
    const PM = { id: "google-2", username: "pm@acme.test" };

    function openTwo(
      workflows: ExpertWorkflowRef[],
      first: string[],
      second: string[],
      uses = [GOOGLE.id, PM.id],
    ) {
      const quinn = expertWith(...workflows);
      openTab({
        experts: [quinn],
        connections: [google(first), google(second, PM)],
        uses: { [quinn.id]: uses },
      });
    }

    it("doesn't add up what each of them allows", async () => {
      openTwo(
        [workflow("Reply to invoices", [READ_MAIL, SEND_MAIL])],
        [READ_MAIL, CHANGE_MAIL],
        [SEND_MAIL],
      );
      const sheet = await openSheet(/Needs sending in Gmail$/);
      expect(
        await sheet.findByText(
          "Design's Google (design@acme.test) is connected without sending in Gmail. Reply to invoices waits for it.",
        ),
      ).toBeDefined();
      expect(sheet.getAllByText("Quinn needs it")).toHaveLength(1);
      expect(
        sheet.getByText(
          "Signs in as pm@acme.test · without Drive, Calendar and reading in Gmail",
        ),
      ).toBeDefined();
    });

    it("needs nothing when one of them allows it all", async () => {
      openTwo(
        [workflow("Reply to invoices", [READ_MAIL, SEND_MAIL])],
        [READ_MAIL],
        [READ_MAIL, SEND_MAIL],
      );
      const sheet = await openSheet(/What can Quinn use\?$/);
      await sheet.findAllByRole("switch", { name: /^Quinn can use Google, / });
      expect(sheet.queryByText(/is connected without/)).toBeNull();
      expect(screen.queryByText(/^Needs /)).toBeNull();
      expect(screen.queryByText(/without sending/)).toBeNull();
    });

    it("lets each serve a workflow of its own", async () => {
      openTwo(
        [
          workflow("Inbox digest", [READ_MAIL]),
          workflow("Month-end pack", CALENDAR),
        ],
        [READ_MAIL],
        CALENDAR,
      );
      const sheet = await openSheet(/What can Quinn use\?$/);
      await sheet.findAllByRole("switch", { name: /^Quinn can use Google, / });
      expect(sheet.queryByText(/needs it/)).toBeNull();
      expect(screen.queryByText(/^Needs /)).toBeNull();
    });

    it("says of each which workflow waits for what", async () => {
      openTwo(
        [
          workflow("Reply to invoices", [READ_MAIL, SEND_MAIL]),
          workflow("Month-end pack", [...CALENDAR, ...DRIVE]),
        ],
        [READ_MAIL],
        CALENDAR,
      );
      const sheet = await openSheet(/Needs /);
      expect(
        await sheet.findByText(
          "Design's Google (design@acme.test) is connected without sending in Gmail. Reply to invoices waits for it.",
        ),
      ).toBeDefined();
      expect(
        sheet.getByText(
          "Design's Google (pm@acme.test) is connected without Drive. Month-end pack waits for it.",
        ),
      ).toBeDefined();
    });
  });

  it("goes by the name of a permission, as the run does", async () => {
    // At Google, changing mail covers sending; our run doesn't look there.
    const quinn = expertWith(workflow("Reply to invoices", [SEND_MAIL]));
    openTab({
      experts: [quinn],
      connections: [google([CHANGE_MAIL])],
      uses: { [quinn.id]: [GOOGLE.id] },
    });
    await openSheet(/Needs sending in Gmail$/);
  });

  it("tells a member who can connect one", async () => {
    signInAs(GRACE);
    const quinn = expertWith(workflow("Month-end pack", CALENDAR));
    openTab(
      {
        permissions: READS,
        experts: [quinn],
        connections: [google(GMAIL)],
        uses: { [quinn.id]: [GOOGLE.id] },
      },
      DESIGN,
    );
    const sheet = await openSheet(
      /Needs Google Calendar\. Nadia can connect it\.$/,
    );
    expect(
      await sheet.findByText(
        "Design's Google is connected without Calendar. Nadia can connect another Google account that allows everything.",
      ),
    ).toBeDefined();
    expect(sheet.queryByText(/can't be added/)).toBeNull();
  });

  it("tells a member what waits while nobody can connect one", async () => {
    signInAs(GRACE);
    servePlanStopped();
    const quinn = expertWith(workflow("Month-end pack", CALENDAR));
    openTab(
      {
        permissions: READS,
        experts: [quinn],
        connections: [google(GMAIL)],
        uses: { [quinn.id]: [GOOGLE.id] },
      },
      DESIGN,
    );
    const sheet = await openSheet(/Needs Google Calendar$/);
    expect(
      await sheet.findByText(
        "Design's Google is connected without Calendar. Month-end pack waits for it.",
      ),
    ).toBeDefined();
    expect(sheet.queryByText(/can't be added/)).toBeNull();
  });

  it("gives an admin no advice that is off while the plan has stopped", async () => {
    servePlanStopped();
    const quinn = expertWith(workflow("Month-end pack", CALENDAR));
    openTab({
      experts: [quinn],
      connections: [google(GMAIL)],
      uses: { [quinn.id]: [GOOGLE.id] },
    });
    const sheet = await openSheet(/Needs Google Calendar$/);
    expect(
      await sheet.findByText(
        "Design's Google is connected without Calendar. Month-end pack waits for it.",
      ),
    ).toBeDefined();
    await waitFor(() => expect(sheet.queryByText(/can't be added/)).toBeNull());
  });

  it("points at another connection that allows it", async () => {
    const quinn = expertWith(workflow("Month-end pack", CALENDAR));
    const other = google(ALL, { id: "google-2", username: "pm@acme.test" });
    openTab({
      experts: [quinn],
      connections: [google(GMAIL), other],
      uses: { [quinn.id]: [GOOGLE.id] },
    });
    const sheet = await openSheet(/Needs Google Calendar$/);
    const rows = await sheet.findAllByRole("listitem", { name: "Google" });
    const marked = rows.filter((row) =>
      within(row).queryByText("Quinn needs it"),
    );
    expect(marked).toHaveLength(1);
    expect(marked[0].textContent).toContain("pm@acme.test");
    expect(sheet.queryByText(/is connected without/)).toBeNull();
  });

  it.each([
    ["it wasn't read what the workflow needs", null, GMAIL],
    ["the connection doesn't say what it allows", CALENDAR, null],
    ["it allows all that is needed", CALENDAR, ALL],
  ])("says nothing when %s", async (_, needed, allowed) => {
    const quinn = expertWith(workflow("Month-end pack", needed));
    openTab({
      experts: [quinn],
      connections: [google(allowed)],
      uses: { [quinn.id]: [GOOGLE.id] },
    });
    const sheet = await openSheet(/What can Quinn use\?$/);
    await sheet.findByRole("switch", { name: /^Quinn can use Google, / });
    expect(sheet.queryByText(/needs it/)).toBeNull();
    expect(screen.queryByText(/^Needs /)).toBeNull();
  });

  it.each([
    [
      CALENDAR,
      GMAIL,
      "Design has Google, without Calendar",
      "Quinn still needs Calendar.",
    ],
    [
      [...DRIVE, ...CALENDAR],
      GMAIL,
      "Design has Google, without Drive and Calendar",
      "Quinn still needs them.",
    ],
    [
      CALENDAR,
      CALENDAR,
      "Design has Google, signed in as design@acme.test",
      "Quinn can use it.",
    ],
  ])(
    "says after connecting what the expert still needs (%#)",
    async (needed, allowed, title, description) => {
      const quinn = expertWith(workflow("Month-end pack", needed));
      openTab({
        experts: [quinn],
        connections: [],
        uses: { [quinn.id]: [] },
        asks: [ask("google", needed, "needs_these")],
      });
      serveSignIn({ scopes: allowed });
      const sheet = await openSheet(/Needs Google$/);
      await userEvent.click(
        await sheet.findByRole("button", { name: "Connect for Design" }),
      );
      const form = within(
        await screen.findByRole("dialog", { name: "Connect a service" }),
      );
      await form.findByText(/^Google will ask/);
      await userEvent.click(
        form.getByRole("button", { name: "Sign in for Design" }),
      );
      await waitFor(() =>
        expect(toastSpy).toHaveBeenCalledWith(
          expect.objectContaining({ title, description }),
        ),
      );
      expect(toastSpy).toHaveBeenCalledTimes(1);
    },
  );

  it("doesn't tell of Google's gap when another service was connected", async () => {
    const quinn = teamExpert("Quinn", {
      workflows: [
        workflow("Month-end pack", CALENDAR),
        { ...workflow("Tasks", null), integration_providers: ["todoist"] },
      ],
    });
    openTab({
      experts: [quinn],
      connections: [google(GMAIL)],
      uses: { [quinn.id]: [GOOGLE.id] },
    });
    serveSignIn({ provider: "todoist", service: "todoist", scopes: [] });
    const sheet = await openSheet(/Needs /);
    await userEvent.click(
      within(await sheet.findByRole("region", { name: "Todoist" })).getByRole(
        "button",
        { name: "Connect for Design" },
      ),
    );
    const form = within(
      await screen.findByRole("dialog", { name: "Connect a service" }),
    );
    await userEvent.click(
      await form.findByRole("button", { name: "Sign in for Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Design has Todoist, signed in as design@acme.test",
          description: "Quinn can use it.",
        }),
      ),
    );
  });

  it("doesn't call a second account that allows the other half enough", async () => {
    const quinn = expertWith(
      workflow("Reply to invoices", [READ_MAIL, SEND_MAIL]),
    );
    openTab({
      experts: [quinn],
      connections: [google([READ_MAIL])],
      uses: { [quinn.id]: [GOOGLE.id] },
      asks: [ask("google", [READ_MAIL, SEND_MAIL], "needs_these")],
    });
    const asked = serveSignIn({ scopes: [SEND_MAIL] });
    const sheet = await openSheet(/Needs sending in Gmail$/);
    await userEvent.click(sheet.getByRole("button", { name: "Done" }));
    const form = await openForm("google");
    await form.findByText(/^Google will ask/);
    await userEvent.click(
      form.getByRole("button", { name: "Sign in for Design" }),
    );
    // All that the workflow needs, not only what was missing.
    await waitFor(() =>
      expect(asked).toEqual([["openid", READ_MAIL, SEND_MAIL]]),
    );
    expect(
      await screen.findByRole("button", { name: /Needs sending in Gmail$/ }),
    ).toBeDefined();
  });

  it("doesn't mistake a key for a sign-in", async () => {
    const quinn = expertWith(workflow("Month-end pack", CALENDAR));
    openTab({
      experts: [quinn],
      connections: [connection("google-3", "google", { title: "A key" })],
      uses: { [quinn.id]: ["google-3"] },
    });
    const sheet = await openSheet(/What can Quinn use\?$/);
    await sheet.findByRole("switch", { name: /^Quinn can use Google, / });
    expect(screen.queryByText(/without/)).toBeNull();
  });

  it("isn't silenced by a key beside the sign-in", async () => {
    const quinn = expertWith(workflow("Month-end pack", CALENDAR));
    openTab({
      experts: [quinn],
      connections: [
        google(GMAIL),
        connection("google-3", "google", { title: "A key" }),
      ],
      uses: { [quinn.id]: [GOOGLE.id, "google-3"] },
    });
    await openSheet(/Needs Google Calendar$/);
  });
});
