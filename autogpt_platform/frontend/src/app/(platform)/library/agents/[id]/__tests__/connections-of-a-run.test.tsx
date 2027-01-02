import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getGetV1GetExecutionDetailsMockHandler,
  getGetV1GetSpecificGraphMockHandler,
  getGetV1GetSpecificGraphResponseMock,
  getGetV1ListGraphExecutionsMockHandler,
  getPostV1ExecuteGraphAgentMockHandler,
  getPostV1ExecuteGraphAgentResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2GetLibraryAgentMockHandler,
  getGetV2GetLibraryAgentResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2GetWorkspaceDetailsMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import {
  getPostV2ExecuteAPresetMockHandler,
  getGetV2GetASpecificPresetMockHandler,
  getGetV2GetASpecificPresetResponseMock,
  getGetV2ListPresetsMockHandler,
  getPostV2SetupTriggerMockHandler,
  getPostV2SetupTriggerResponseMock,
} from "@/app/api/__generated__/endpoints/presets/presets.msw";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { DESIGN, ORG_ID } from "@/app/(platform)/teams/__tests__/fixtures";
import {
  GOOGLE,
  SLACK,
  STRIPE,
  servePlanStopped,
} from "@/app/(platform)/teams/[teamId]/__tests__/experts";
import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { server } from "@/mocks/mock-server";
import CredentialsProvider from "@/providers/agent-credentials/credentials-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { RunAgentModal } from "../components/NewAgentLibraryView/components/modals/RunAgentModal/RunAgentModal";
import { NewAgentLibraryView } from "../components/NewAgentLibraryView/NewAgentLibraryView";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "library-agent" }),
  usePathname: () => "/library/agents/library-agent",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
  useFlagStatus: () => ({ enabled: false, ready: true }),
}));

const NO_PAGE = {
  total_items: 0,
  total_pages: 0,
  current_page: 1,
  page_size: 20,
};

const MY_STRIPE = {
  id: "mine-2",
  provider: "stripe",
  type: "api_key",
  title: "My payments",
  scopes: null,
  is_system: false,
};

const MY_GOOGLE = {
  id: "mine-1",
  provider: "google",
  type: "oauth2",
  title: GRACE.email,
  username: GRACE.email,
  scopes: [],
  is_system: false,
};

function field(provider: string, type: string, scopes?: string[]) {
  return fieldOf([provider], type, scopes);
}

function fieldOf(providers: string[], type: string, scopes?: string[]) {
  const [provider] = providers;
  return {
    credentials_provider: providers,
    credentials_types: [type],
    credentials_scopes: scopes,
    title: "Credentials",
    type: "object",
    properties: {
      id: { title: "Id", type: "string" },
      provider: { const: provider, type: "string" },
      type: { const: type, type: "string" },
    },
    required: ["id", "provider", "type"],
  };
}

type SharedAnswer = Response | Promise<Response>;

interface Workflow {
  needs: Record<string, ReturnType<typeof field>>;
  mine?: unknown[];
  // Null: it can't be read. A function answers each time it is asked.
  shared?: SharedCredentialMeta[] | null | (() => SharedAnswer);
  // Services the platform has a key for.
  platform?: string[];
  // Null for one's own.
  organizationID?: string | null;
  queryClient?: QueryClient;
  isTrigger?: boolean;
  // The form opened from elsewhere, as an expert's page does.
  isOnItsOwn?: boolean;
  // What a finished run, or a template, holds.
  ran?: LibraryAgentPreset["credentials"];
  template?: LibraryAgentPreset["credentials"];
}

function heldOf({ id, provider, title }: SharedCredentialMeta) {
  return { id, provider, type: "api_key" as const, title };
}

const down = () => HttpResponse.json({ detail: "Down" }, { status: 400 });

/** One of Design's workflows. */
function openWorkflow({
  needs,
  mine = [],
  shared = [],
  isTrigger = false,
  isOnItsOwn = false,
  ran,
  template,
  platform = [],
  organizationID = ORG_ID,
  queryClient,
}: Workflow) {
  serveTeam();
  const started: { credentials_inputs?: Record<string, { id: string }> }[] = [];
  const setUp: { agent_credentials?: Record<string, { id: string }> }[] = [];
  const fromTemplate: { credential_inputs?: unknown }[] = [];
  const past: GraphExecutionMeta = {
    id: "past-run",
    user_id: GRACE.id,
    organization_id: ORG_ID,
    team_id: DESIGN.id,
    graph_id: "graph-1",
    graph_version: 1,
    inputs: {},
    credential_inputs: ran ?? null,
    nodes_input_masks: {},
    preset_id: null,
    status: AgentExecutionStatus.COMPLETED,
    started_at: new Date("2026-11-20T10:00:00Z"),
    ended_at: new Date("2026-11-20T10:01:00Z"),
    stats: null,
  };
  const runs = ran ? [past] : [];
  const preset = getGetV2GetASpecificPresetResponseMock({
    id: "template-1",
    graph_id: "graph-1",
    graph_version: 1,
    name: "Weekly",
    inputs: {},
    credentials: template ?? {},
    webhook_id: null,
    webhook: null,
  });
  const presets = template ? [preset] : [];
  const graph = getGetV1GetSpecificGraphResponseMock({
    id: "graph-1",
    version: 1,
    links: [],
    nodes: [],
    sub_graphs: [],
  });
  const run = getPostV1ExecuteGraphAgentResponseMock({
    id: "new-run",
    graph_id: "graph-1",
  });
  const agent = getGetV2GetLibraryAgentResponseMock({
    id: "library-agent",
    graph_id: "graph-1",
    graph_version: 1,
    organization_id: organizationID,
    team_id: organizationID && DESIGN.id,
    can_access_graph: true,
    input_schema: { type: "object", properties: {} },
    credentials_input_schema: {
      type: "object",
      properties: needs,
      required: Object.keys(needs),
    },
    has_external_trigger: isTrigger,
    trigger_setup_info: isTrigger
      ? {
          provider: "stripe",
          config_schema: { type: "object", properties: {} },
          credentials_input_name: "stripe",
        }
      : null,
    has_human_in_the_loop: false,
    recommended_schedule_cron: null,
  });
  server.use(
    getGetV2GetLibraryAgentMockHandler(agent),
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json(
        [
          "google",
          "github",
          "stripe",
          "slack",
          "webflow",
          "openai",
          "anthropic",
        ].map((name) => ({
          name,
          description: name,
        })),
      ),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json(platform),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json(mine)),
    http.get("*/api/integrations/shared-credentials", () => {
      if (typeof shared === "function") return shared();
      return shared ? HttpResponse.json(shared) : down();
    }),
    getGetV1ListGraphExecutionsMockHandler({
      executions: runs,
      pagination: { ...NO_PAGE, total_items: runs.length },
    }),
    getGetV1ListExecutionSchedulesForAGraphMockHandler([]),
    getGetV2ListPresetsMockHandler({
      presets,
      pagination: { ...NO_PAGE, total_items: presets.length },
    }),
    getGetV2GetASpecificPresetMockHandler(preset),
    getPostV2ExecuteAPresetMockHandler(async ({ request }) => {
      fromTemplate.push(
        (await request.json()) as (typeof fromTemplate)[number],
      );
      return run;
    }),
    getPostV2SetupTriggerMockHandler(async ({ request }) => {
      setUp.push((await request.json()) as (typeof setUp)[number]);
      return getPostV2SetupTriggerResponseMock({
        id: "new-trigger",
        graph_id: "graph-1",
      });
    }),
    getGetV1GetSpecificGraphMockHandler(graph),
    getGetV1GetExecutionDetailsMockHandler({
      ...past,
      inputs: {},
      outputs: {},
      node_executions: [],
    }),
    getPostV1ExecuteGraphAgentMockHandler(async ({ request }) => {
      started.push((await request.json()) as (typeof started)[number]);
      return run;
    }),
  );
  const shown = ran
    ? "activeTab=runs&activeItem=past-run"
    : template
      ? "activeTab=templates&activeItem=template-1"
      : undefined;
  render(
    <CredentialsProvider>
      <NuqsTestingAdapter hasMemory searchParams={shown}>
        {isOnItsOwn ? (
          <RunAgentModal
            agent={agent}
            triggerSlot={<button>Setup your task</button>}
          />
        ) : (
          <NewAgentLibraryView />
        )}
      </NuqsTestingAdapter>
    </CredentialsProvider>,
    { queryClient },
  );
  return { started, setUp, fromTemplate };
}

/** The same with its run form open. */
async function openRunForm(workflow: Workflow) {
  const { started, setUp } = openWorkflow(workflow);
  await userEvent.click(
    await screen.findByRole("button", { name: "Setup your task" }),
  );
  await screen.findByText("It runs with these connections.");
  return { started, setUp };
}

async function clickWhenOn(name: string) {
  const button = await screen.findByRole("button", { name });
  await waitFor(() => expect(button.hasAttribute("disabled")).toBe(false));
  await userEvent.click(button);
}

describe("Whose connection a run uses", () => {
  beforeEach(() => signInAs(GRACE));
  afterEach(signOut);

  it("starts on the team's where it is the only one, and says so", async () => {
    const { started } = await openRunForm({
      needs: {
        stripe: field("stripe", "api_key"),
        google: field("google", "oauth2"),
      },
      mine: [MY_GOOGLE],
      shared: [STRIPE, SLACK],
    });
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Design's, Acme payments",
      }),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", {
        name: `Google: Yours, ${GRACE.email}`,
      }),
    ).toBeDefined();

    await clickWhenOn("Start Task");
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.stripe.id).toBe(STRIPE.id);
    expect(started[0].credentials_inputs?.google.id).toBe(MY_GOOGLE.id);
  });

  it("registers a trigger with the person's own only", async () => {
    const { setUp } = await openRunForm({
      needs: {
        stripe: field("stripe", "api_key"),
        slack: field("slack", "api_key"),
      },
      mine: [MY_STRIPE],
      shared: [STRIPE, SLACK],
      isTrigger: true,
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Stripe: Yours, My payments" }),
    );
    const menu = within(await screen.findByRole("menu"));
    expect(
      menu.getByText("A trigger needs a connection of your own."),
    ).toBeDefined();
    expect(menu.queryByText(/Acme payments/)).toBeNull();
    await userEvent.keyboard("{Escape}");

    await userEvent.type(
      await screen.findByRole("textbox", { name: "Trigger Name" }),
      "New payment",
    );
    await clickWhenOn("Set up Trigger");
    await waitFor(() => expect(setUp).toHaveLength(1));
    expect(setUp[0].agent_credentials?.stripe.id).toBe(MY_STRIPE.id);
    expect(setUp[0].agent_credentials?.slack.id).toBe(SLACK.id);
  });

  it.each([
    ["on the workflow's page", false],
    ["elsewhere", true],
  ])(
    "asks for the person's own of a trigger set up %s",
    async (_, isOnItsOwn) => {
      await openRunForm({
        isOnItsOwn,
        needs: { stripe: field("stripe", "api_key") },
        shared: [STRIPE],
        isTrigger: true,
      });
      const missing = within(
        await screen.findByRole("region", { name: "Stripe" }),
      );
      expect(missing.getByText("Missing")).toBeDefined();
      expect(
        missing.getByText("A trigger needs a connection of your own."),
      ).toBeDefined();
    },
  );

  it("says whose a finished run used", async () => {
    openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      shared: [STRIPE],
      ran: { stripe: heldOf(STRIPE) },
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Your input" }),
    );
    expect(await screen.findByText("Design's · Acme payments")).toBeDefined();
  });

  it.each([
    ["can't be told where the team's couldn't be read", null, "Acme payments"],
    ["was deleted", [], "Acme payments (deleted)"],
  ])("says of a finished run's that it %s", async (_, shared, said) => {
    openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      shared,
      ran: { stripe: heldOf(STRIPE) },
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Your input" }),
    );
    expect(await screen.findByText(said)).toBeDefined();
  });

  it("keeps what a template holds where the team's couldn't be read", async () => {
    const { fromTemplate } = openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      mine: [MY_STRIPE],
      shared: null,
      template: { stripe: heldOf(STRIPE) },
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Stripe: Acme payments" }),
    );
    expect(
      await screen.findByRole("menuitem", { name: "My payments" }),
    ).toBeDefined();
    await userEvent.keyboard("{Escape}");
    await clickWhenOn("Start task from template");
    await waitFor(() => expect(fromTemplate).toHaveLength(1));
    // Nothing else than what the template holds.
    expect(fromTemplate[0].credential_inputs).toBeUndefined();
  });

  const ANTHROPIC = { ...STRIPE, id: "anthropic-1", provider: "anthropic" };

  it.each([
    [
      "the person's own before the team's",
      [MY_STRIPE],
      "Stripe: Yours, My payments",
    ],
    ["the team's without one", [], "Anthropic: Design's, Acme payments"],
  ])("starts a field open to two services on %s", async (_, mine, name) => {
    await openRunForm({
      needs: { model: fieldOf(["anthropic", "stripe"], "api_key") },
      mine,
      shared: [ANTHROPIC],
    });
    expect(await screen.findByRole("button", { name })).toBeDefined();
  });

  it.each([
    [
      "the person's own",
      [MY_STRIPE],
      MY_STRIPE.id,
      "Stripe: Yours, My payments",
    ],
    [
      "the team's without one",
      [],
      ANTHROPIC.id,
      "Anthropic: Design's, Acme payments",
    ],
  ])(
    "starts a field that the platform has a key for, too, on %s",
    async (_, mine, id, name) => {
      const { started } = await openRunForm({
        needs: { model: fieldOf(["anthropic", "stripe"], "api_key") },
        mine,
        shared: [ANTHROPIC],
        // It has one of another kind, which doesn't fit.
        platform: ["anthropic"],
      });
      // The platform's keys can be known later than the team's.
      await screen.findByRole("button", { name });
      await clickWhenOn("Start Task");
      await waitFor(() => expect(started).toHaveLength(1));
      expect(started[0].credentials_inputs?.model.id).toBe(id);
    },
  );

  it("keeps to the person's own, and offers the team's and the organization's", async () => {
    const acmes = { ...GOOGLE, id: "google-2", username: "all@acme.test" };
    await openRunForm({
      needs: { google: field("google", "oauth2") },
      mine: [MY_GOOGLE],
      shared: [GOOGLE, { ...acmes, owner_type: "ORG", team_id: null }],
    });
    await userEvent.click(
      await screen.findByRole("button", {
        name: `Google: Yours, ${GRACE.email}`,
      }),
    );
    const menu = within(await screen.findByRole("menu"));
    expect(
      menu.getAllByRole("group").map((group) => group.textContent),
    ).toEqual([
      expect.stringMatching(/^Yours.*grace@acme\.test$/),
      expect.stringMatching(
        /^Design's.*design@acme\.testEveryone in Design acts as this account$/,
      ),
      expect.stringMatching(
        /^Acme's.*all@acme\.testEveryone at Acme acts as this account$/,
      ),
    ]);
    expect(
      menu.getByRole("menuitem", { name: "Connect another of mine" }),
    ).toBeDefined();

    await userEvent.click(
      menu.getByRole("menuitem", { name: /^design@acme\.test/ }),
    );
    expect(
      await screen.findByRole("button", {
        name: "Google: Design's, design@acme.test",
      }),
    ).toBeDefined();
  });

  it("says who could connect one for the team", async () => {
    await openRunForm({
      needs: { google: field("google", "oauth2") },
      mine: [MY_GOOGLE],
    });
    await userEvent.click(
      await screen.findByRole("button", { name: /^Google: Yours/ }),
    );
    expect(
      await within(await screen.findByRole("menu")).findByText(
        "Design has none. Nadia can connect it.",
      ),
    ).toBeDefined();
  });

  const GMAIL = "https://www.googleapis.com/auth/gmail.readonly";
  const CALENDAR = "https://www.googleapis.com/auth/calendar";

  it("starts on the team's where the person's own doesn't allow enough", async () => {
    const { started } = await openRunForm({
      needs: { google: field("google", "oauth2", [GMAIL, CALENDAR]) },
      mine: [{ ...MY_GOOGLE, scopes: [GMAIL] }],
      shared: [{ ...GOOGLE, scopes: [GMAIL, CALENDAR] }],
    });
    expect(
      await screen.findByRole("button", {
        name: "Google: Design's, design@acme.test",
      }),
    ).toBeDefined();
    await clickWhenOn("Start Task");
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.google.id).toBe(GOOGLE.id);
  });

  it("says what the team's lacks, and not that there is none", async () => {
    await openRunForm({
      needs: { google: field("google", "oauth2", [GMAIL, CALENDAR]) },
      shared: [{ ...GOOGLE, scopes: [GMAIL] }],
    });
    const missing = within(
      await screen.findByRole("region", { name: "Google" }),
    );
    expect(
      await missing.findByText(
        "Design's Google is connected without Calendar. Nadia Rahman can connect another Google account that allows everything.",
      ),
    ).toBeDefined();
  });

  it("says it of another service without naming the part", async () => {
    const github = {
      ...GOOGLE,
      provider: "github",
      service: "github",
      scopes: ["read:user"],
    };
    await openRunForm({
      needs: { github: field("github", "oauth2", ["repo"]) },
      shared: [github],
    });
    const missing = within(
      await screen.findByRole("region", { name: "GitHub" }),
    );
    expect(
      await missing.findByText(
        "Design's GitHub doesn't allow everything this workflow needs. Nadia Rahman can connect another GitHub account that allows everything.",
      ),
    ).toBeDefined();
  });

  it("says it in the list too, where the person's own is used", async () => {
    await openRunForm({
      needs: { google: field("google", "oauth2", [GMAIL, CALENDAR]) },
      mine: [{ ...MY_GOOGLE, scopes: [GMAIL, CALENDAR] }],
      shared: [{ ...GOOGLE, scopes: [CALENDAR] }],
    });
    await userEvent.click(
      await screen.findByRole("button", { name: /^Google: Yours/ }),
    );
    expect(
      await within(await screen.findByRole("menu")).findByText(
        "Design's Google is connected without Gmail.",
      ),
    ).toBeDefined();
  });

  it("says what the organization's lacks beside its own mark", async () => {
    await openRunForm({
      needs: { google: field("google", "oauth2", [GMAIL, CALENDAR]) },
      mine: [{ ...MY_GOOGLE, scopes: [GMAIL, CALENDAR] }],
      shared: [
        { ...GOOGLE, scopes: [GMAIL], owner_type: "ORG", team_id: null },
      ],
    });
    await userEvent.click(
      await screen.findByRole("button", { name: /^Google: Yours/ }),
    );
    const menu = within(await screen.findByRole("menu"));
    expect(
      within(menu.getByRole("group", { name: "Acme's" })).getByText(
        "Acme's Google is connected without Calendar.",
      ),
    ).toBeDefined();
    expect(
      await within(menu.getByRole("group", { name: "Design's" })).findByText(
        "Design has none. Nadia can connect it.",
      ),
    ).toBeDefined();
  });

  it("doesn't call it missing where the team's couldn't be read", async () => {
    await openRunForm({
      needs: {
        webflow: field("webflow", "api_key"),
        google: field("google", "oauth2"),
      },
      mine: [MY_GOOGLE],
      shared: null,
    });
    const unread = "Couldn't load Design's connections.";
    const webflow = within(
      await screen.findByRole("region", { name: "Webflow" }),
    );
    expect(await webflow.findByText(unread)).toBeDefined();
    expect(webflow.queryByText("Missing")).toBeNull();
    await userEvent.click(
      await screen.findByRole("button", { name: /^Google: Yours/ }),
    );
    expect(
      await within(await screen.findByRole("menu")).findByText(unread),
    ).toBeDefined();
  });

  it("connects nothing new once the plan has stopped", async () => {
    servePlanStopped("none");
    // No new run starts then, but a template can still be changed.
    openWorkflow({
      needs: {
        webflow: field("webflow", "api_key"),
        google: field("google", "oauth2"),
      },
      mine: [MY_GOOGLE],
      template: {},
    });
    const webflow = within(
      await screen.findByRole("region", { name: "Webflow" }),
    );
    await waitFor(() =>
      expect(
        webflow.getByRole("button", { name: "Connect my own Webflow" }),
      ).toHaveProperty("disabled", true),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: /^Google: Yours/ }),
    );
    const connect = await screen.findByRole("menuitem", {
      name: /^Connect another of mine/,
    });
    expect(connect.getAttribute("aria-disabled")).toBe("true");
    expect(connect.textContent).toContain("Starts when Acme has a plan");
  });

  it("says what is missing, and whom to ask", async () => {
    await openRunForm({ needs: { webflow: field("webflow", "api_key") } });
    const missing = within(
      await screen.findByRole("region", { name: "Webflow" }),
    );
    expect(missing.getByText("Missing")).toBeDefined();
    expect(
      await missing.findByText("Design hasn't connected it. Nadia Rahman can."),
    ).toBeDefined();
    expect(missing.getByText("Only you could use it.")).toBeDefined();
    await userEvent.click(
      missing.getByRole("button", { name: "Connect my own Webflow" }),
    );
    expect(await screen.findByRole("button", { name: "Cancel" })).toBeDefined();
  });

  it("leaves a workflow of one's own as it was", async () => {
    const asked = vi.fn();
    openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      mine: [MY_STRIPE],
      shared: () => {
        asked();
        return HttpResponse.json([STRIPE]);
      },
      organizationID: null,
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Setup your task" }),
    );
    expect(await screen.findByText("Task Credentials")).toBeDefined();
    expect(await screen.findByText(/My payments/)).toBeDefined();
    expect(screen.queryByText("It runs with these connections.")).toBeNull();
    expect(screen.queryByText(/Acme payments/)).toBeNull();
    expect(asked).not.toHaveBeenCalled();
  });

  it("calls nothing missing or deleted while the team's are on their way", async () => {
    const answer = Promise.withResolvers<Response>();
    openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      shared: () => answer.promise,
      ran: { stripe: heldOf(STRIPE) },
    });
    try {
      await userEvent.click(
        await screen.findByRole("button", { name: "Your input" }),
      );
      await screen.findAllByText(/Your input/);
      expect(screen.queryByText(/deleted/)).toBeNull();
      expect(screen.queryByText("Missing")).toBeNull();
    } finally {
      answer.resolve(HttpResponse.json([STRIPE]));
    }
    expect(await screen.findByText("Design's · Acme payments")).toBeDefined();
    expect(screen.queryByText(/deleted/)).toBeNull();
  });

  it("waits for the team's name before it says whose a connection is", async () => {
    const details = Promise.withResolvers<Response>();
    openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      shared: [STRIPE],
      ran: { stripe: heldOf(STRIPE) },
    });
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/:teamId", () => details.promise),
    );
    try {
      await userEvent.click(
        await screen.findByRole("button", { name: "Your input" }),
      );
      await expect(
        screen.findByText(/Acme payments/, undefined, { timeout: 500 }),
      ).rejects.toThrow();
    } finally {
      details.resolve(HttpResponse.json(DESIGN));
    }
    expect(await screen.findByText("Design's · Acme payments")).toBeDefined();
  });

  it("offers the person's own after the first failure, and the team's once they can be read", async () => {
    const second = Promise.withResolvers<Response>();
    const answers = [down, () => second.promise];
    await openRunForm({
      needs: {
        google: field("google", "oauth2"),
        stripe: field("stripe", "api_key"),
      },
      mine: [MY_GOOGLE],
      shared: () => answers.shift()!(),
      queryClient: new QueryClient({
        defaultOptions: { queries: { retry: 3, retryDelay: 10 } },
      }),
    });
    try {
      expect(
        await screen.findByRole("button", {
          name: `Google: Yours, ${GRACE.email}`,
        }),
      ).toBeDefined();
      expect(
        await screen.findByText("Couldn't load Design's connections."),
      ).toBeDefined();
      await waitFor(() => expect(answers).toHaveLength(0));
      // It is being asked again, and the form stays.
      expect(
        screen.getByRole("button", { name: `Google: Yours, ${GRACE.email}` }),
      ).toBeDefined();
    } finally {
      second.resolve(HttpResponse.json([STRIPE]));
    }
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Design's, Acme payments",
      }),
    ).toBeDefined();
  });

  it("keeps what was typed when the organization is known later", async () => {
    const { orgs } = useOrgTeamStore.getState();
    useOrgTeamStore.setState({ orgs: [] });
    openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      mine: [MY_STRIPE],
      isTrigger: true,
      isOnItsOwn: true,
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Setup your task" }),
    );
    const typed = await screen.findByRole("textbox", { name: "Trigger Name" });
    await userEvent.type(typed, "New payment");
    act(() => useOrgTeamStore.setState({ orgs }));
    expect(
      await screen.findByText("It runs with these connections."),
    ).toBeDefined();
    expect(
      screen.getByRole("textbox", { name: "Trigger Name" }),
    ).toHaveProperty("value", "New payment");
  });

  // A link names the workflow's organization, and doesn't open it.
  it.each([
    ["one's own place is open", { id: "org-me", isPersonal: true }],
    ["another company is open", { id: "org-other", isPersonal: false }],
  ])("keeps the team's connection where %s", async (_, other) => {
    const { orgs } = useOrgTeamStore.getState();
    useOrgTeamStore.setState({
      orgs: [...orgs, { ...orgs[0], ...other, name: "Other" }],
      activeOrgID: other.id,
    });
    const { fromTemplate } = openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      mine: [MY_STRIPE],
      shared: [STRIPE],
      template: { stripe: heldOf(STRIPE) },
    });
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Design's, Acme payments",
      }),
    ).toBeDefined();
    await clickWhenOn("Start task from template");
    await waitFor(() => expect(fromTemplate).toHaveLength(1));
    expect(fromTemplate[0].credential_inputs).toBeUndefined();
  });

  it("calls nothing deleted in an organization that isn't on the list", async () => {
    useOrgTeamStore.setState({ orgs: [] });
    const { started } = openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      mine: [MY_STRIPE],
      ran: { stripe: heldOf(STRIPE) },
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Your input" }),
    );
    expect(await screen.findByText("Acme payments")).toBeDefined();
    await clickWhenOn("Rerun task");
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.stripe.id).toBe(STRIPE.id);
    expect(screen.queryByText(/deleted/)).toBeNull();
  });

  it('says "the team" while its name isn\'t known', async () => {
    const details = vi.fn();
    const opened = openRunForm({
      needs: { google: field("google", "oauth2") },
      shared: [GOOGLE],
    });
    server.use(
      http.get("*/api/orgs/:orgId/workspaces/:teamId", () => {
        details();
        return down();
      }),
    );
    await opened;
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Google: The team's, design@acme.test",
      }),
    );
    expect(details).toHaveBeenCalled();
    expect(
      await screen.findByText("Everyone in the team acts as this account"),
    ).toBeDefined();
  });

  it("shows what is missing outside of the closed section", async () => {
    await openRunForm({
      needs: { google: field("google", "oauth2") },
      platform: ["google"],
    });
    const missing = within(
      await screen.findByRole("region", { name: "Google" }),
    );
    expect(
      await missing.findByText("Design hasn't connected it. Nadia Rahman can."),
    ).toBeDefined();
    expect(screen.queryByText(/System credentials/)).toBeNull();
  });

  it("asks the team again before a rerun calls its connection deleted", async () => {
    // Connected after the page was opened.
    const answers = [[], [STRIPE]];
    const { started } = openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      shared: () =>
        HttpResponse.json(answers.length > 1 ? answers.shift() : answers[0]),
      ran: { stripe: heldOf(STRIPE) },
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Your input" }),
    );
    await screen.findByText("Acme payments (deleted)");
    await clickWhenOn("Rerun task");
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.stripe.id).toBe(STRIPE.id);
    // The page knows it by then too.
    expect(await screen.findByText("Design's · Acme payments")).toBeDefined();
  });

  it("reruns with the team's connection where the team's couldn't be read", async () => {
    const { started } = openWorkflow({
      needs: { stripe: field("stripe", "api_key") },
      mine: [MY_STRIPE],
      shared: null,
      ran: { stripe: heldOf(STRIPE) },
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Your input" }),
    );
    await screen.findByText("Acme payments");
    await clickWhenOn("Rerun task");
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.stripe.id).toBe(STRIPE.id);
  });

  it("names the organization's owner for a workflow of General", async () => {
    const opened = openRunForm({
      needs: { webflow: field("webflow", "api_key") },
    });
    server.use(
      getGetV2GetWorkspaceDetailsMockHandler({ ...DESIGN, is_default: true }),
    );
    await opened;
    expect(
      await screen.findByText("Acme hasn't connected it. Nicholas can."),
    ).toBeDefined();
  });
});
