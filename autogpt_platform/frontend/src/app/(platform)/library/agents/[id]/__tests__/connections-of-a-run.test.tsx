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
import { getGetV2ListPresetsMockHandler } from "@/app/api/__generated__/endpoints/presets/presets.msw";
import { getGetV1ListExecutionSchedulesForAGraphMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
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
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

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
  return {
    credentials_provider: [provider],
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

interface Workflow {
  needs: Record<string, ReturnType<typeof field>>;
  mine?: unknown[];
  // Null: it can't be read.
  shared?: SharedCredentialMeta[] | null;
  isTrigger?: boolean;
}

/** One of Design's workflows, with its run form open. */
async function openRunForm({
  needs,
  mine = [],
  shared = [],
  isTrigger = false,
}: Workflow) {
  serveTeam();
  const started: { credentials_inputs?: Record<string, { id: string }> }[] = [];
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
  server.use(
    getGetV2GetLibraryAgentMockHandler(
      getGetV2GetLibraryAgentResponseMock({
        id: "library-agent",
        graph_id: "graph-1",
        graph_version: 1,
        organization_id: ORG_ID,
        team_id: DESIGN.id,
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
      }),
    ),
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json(
        ["google", "github", "stripe", "slack", "webflow"].map((name) => ({
          name,
          description: name,
        })),
      ),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json(mine)),
    http.get("*/api/integrations/shared-credentials", () =>
      shared
        ? HttpResponse.json(shared)
        : HttpResponse.json({ detail: "Down" }, { status: 400 }),
    ),
    getGetV1ListGraphExecutionsMockHandler({
      executions: [],
      pagination: NO_PAGE,
    }),
    getGetV1ListExecutionSchedulesForAGraphMockHandler([]),
    getGetV2ListPresetsMockHandler({ presets: [], pagination: NO_PAGE }),
    getGetV1GetSpecificGraphMockHandler(graph),
    getGetV1GetExecutionDetailsMockHandler(),
    getPostV1ExecuteGraphAgentMockHandler(async ({ request }) => {
      started.push((await request.json()) as (typeof started)[number]);
      return run;
    }),
  );
  render(
    <CredentialsProvider>
      <NuqsTestingAdapter hasMemory>
        <NewAgentLibraryView />
      </NuqsTestingAdapter>
    </CredentialsProvider>,
  );
  await userEvent.click(
    await screen.findByRole("button", { name: "Setup your task" }),
  );
  await screen.findByText("It runs with these connections.");
  return started;
}

describe("Whose connection a run uses", () => {
  beforeEach(() => signInAs(GRACE));
  afterEach(signOut);

  it("starts on the team's where it is the only one, and says so", async () => {
    const started = await openRunForm({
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

    const start = await screen.findByRole("button", { name: "Start Task" });
    await waitFor(() => expect(start.hasAttribute("disabled")).toBe(false));
    await userEvent.click(start);
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.stripe.id).toBe(STRIPE.id);
    expect(started[0].credentials_inputs?.google.id).toBe(MY_GOOGLE.id);
  });

  it("says the same of a trigger", async () => {
    await openRunForm({
      needs: { stripe: field("stripe", "api_key") },
      shared: [STRIPE],
      isTrigger: true,
    });
    expect(
      await screen.findByRole("button", { name: "Set up Trigger" }),
    ).toBeDefined();
  });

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
      menu.getByRole("menuitem", { name: /design@acme\.test/ }),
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
    const started = await openRunForm({
      needs: { google: field("google", "oauth2", [GMAIL, CALENDAR]) },
      mine: [{ ...MY_GOOGLE, scopes: [GMAIL] }],
      shared: [{ ...GOOGLE, scopes: [GMAIL, CALENDAR] }],
    });
    expect(
      await screen.findByRole("button", {
        name: "Google: Design's, design@acme.test",
      }),
    ).toBeDefined();
    const start = await screen.findByRole("button", { name: "Start Task" });
    await waitFor(() => expect(start.hasAttribute("disabled")).toBe(false));
    await userEvent.click(start);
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
    await userEvent.click(
      await screen.findByRole("button", { name: /^Google: Yours/ }),
    );
    expect(
      await within(await screen.findByRole("menu")).findByText(unread),
    ).toBeDefined();
  });

  it("connects nothing new once the plan has stopped", async () => {
    servePlanStopped("none");
    await openRunForm({
      needs: {
        webflow: field("webflow", "api_key"),
        google: field("google", "oauth2"),
      },
      mine: [MY_GOOGLE],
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
});
