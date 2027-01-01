import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getGetV1GetSpecificGraphResponseMock,
  getPostV1ExecuteGraphAgentResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import { DESIGN, ORG_ID } from "@/app/(platform)/teams/__tests__/fixtures";
import {
  DESIGN_MEMBERS,
  EVERYONE,
  GRACE,
  orgMember,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { server } from "@/mocks/mock-server";
import CredentialsProvider from "@/providers/agent-credentials/credentials-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";

import { RunAgentModal } from "../components/NewAgentLibraryView/components/modals/RunAgentModal/RunAgentModal";

// A link names a workflow of Acme's while Birch is open.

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

const BIRCH = "org-birch";

interface Own {
  id: string;
  provider: string;
  type: string;
  title: string;
  scopes?: string[];
}

const IN_ACME: Own = {
  id: "acme-1",
  provider: "stripe",
  type: "api_key",
  title: "My key in Acme",
};
const IN_BIRCH: Own = { ...IN_ACME, id: "birch-1", title: "My key in Birch" };

/** A server that answers each organization with its own, as the real one. */
function serveBoth(own: Record<string, Own[]>) {
  serveTeam();
  const asked: string[] = [];
  const started: { credentials_inputs?: Record<string, { id: string }> }[] = [];
  const orgOf = (request: Request) => request.headers.get("X-Org-Id") ?? "";
  const refused = () => HttpResponse.json({ detail: "No" }, { status: 403 });
  function made(request: Request, type: string, provider: string) {
    const one = { ...IN_ACME, id: "new-1", type, provider, title: "A new one" };
    (own[orgOf(request)] ??= []).push(one);
    return HttpResponse.json({ ...one, made_new: true });
  }
  server.events.on("request:start", ({ request }) => {
    const path = new URL(request.url).pathname.replace("/api/proxy", "");
    asked.push(`${orgOf(request)} ${request.method} ${path}`);
  });
  server.use(
    getGetV1ListProvidersMockHandler(
      ["stripe", "google"].map((name) => ({
        name,
        service: name,
        description: name,
        supported_auth_types: ["api_key", "oauth2", "user_password"],
      })),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", ({ request }) =>
      HttpResponse.json(own[orgOf(request)] ?? []),
    ),
    http.get("*/api/integrations/shared-credentials", () =>
      HttpResponse.json([]),
    ),
    http.post(
      "*/api/integrations/:provider/credentials",
      async ({ request, params }) => {
        const { type } = (await request.clone().json()) as { type: string };
        return made(request, type, String(params.provider));
      },
    ),
    // The connection is kept where the sign-in began.
    http.get("*/api/integrations/:provider/login", ({ request }) =>
      orgOf(request) === ORG_ID
        ? HttpResponse.json({
            login_url: "https://service.test",
            state_token: "a-state",
          })
        : refused(),
    ),
    http.post("*/api/integrations/:provider/callback", ({ request, params }) =>
      made(request, "oauth2", String(params.provider)),
    ),
    http.get(`*/api/orgs/${ORG_ID}/members`, ({ request }) =>
      orgOf(request) === ORG_ID
        ? HttpResponse.json(EVERYONE.map(orgMember))
        : refused(),
    ),
    http.get(
      `*/api/orgs/${ORG_ID}/workspaces/${DESIGN.id}/members`,
      ({ request }) =>
        orgOf(request) === ORG_ID
          ? HttpResponse.json(DESIGN_MEMBERS)
          : refused(),
    ),
    http.get(`*/api/orgs/${ORG_ID}/workspaces/${DESIGN.id}`, ({ request }) =>
      orgOf(request) === ORG_ID ? HttpResponse.json(DESIGN) : refused(),
    ),
    http.get("*/api/graphs/graph-1", ({ request }) =>
      orgOf(request) === ORG_ID
        ? HttpResponse.json(
            getGetV1GetSpecificGraphResponseMock({
              id: "graph-1",
              version: 1,
              nodes: [],
              links: [],
              sub_graphs: [],
            }),
          )
        : HttpResponse.json({ detail: "Not found" }, { status: 404 }),
    ),
    http.post("*/api/graphs/graph-1/execute/1", async ({ request }) => {
      const sent = (await request.json()) as (typeof started)[number];
      const { id } = Object.values(sent.credentials_inputs ?? {})[0] ?? {};
      if (!own[orgOf(request)]?.some((one) => one.id === id))
        return HttpResponse.json(
          { detail: "Unknown credentials" },
          { status: 400 },
        );
      started.push(sent);
      return HttpResponse.json(
        getPostV1ExecuteGraphAgentResponseMock({ id: "new-run" }),
      );
    }),
  );
  return { asked, started };
}

async function openRunForm({ provider = "stripe", type = "api_key" } = {}) {
  const agent = getGetV2GetLibraryAgentResponseMock({
    id: "library-agent",
    graph_id: "graph-1",
    graph_version: 1,
    organization_id: ORG_ID,
    team_id: DESIGN.id,
    can_access_graph: true,
    input_schema: { type: "object", properties: {} },
    credentials_input_schema: {
      type: "object",
      properties: {
        needed: {
          credentials_provider: [provider],
          credentials_types: [type],
          title: "Credentials",
          type: "object",
          properties: {
            id: { title: "Id", type: "string" },
            provider: { const: provider, type: "string" },
            type: { const: type, type: "string" },
          },
          required: ["id", "provider", "type"],
        },
      },
      required: ["needed"],
    },
    has_external_trigger: false,
    trigger_setup_info: null,
    has_human_in_the_loop: false,
    recommended_schedule_cron: null,
  });
  render(
    <CredentialsProvider>
      <NuqsTestingAdapter hasMemory>
        <RunAgentModal agent={agent} triggerSlot={<button>Open</button>} />
      </NuqsTestingAdapter>
    </CredentialsProvider>,
  );
  await userEvent.click(screen.getByRole("button", { name: "Open" }));
  await screen.findByText("It runs with these connections.");
}

async function startTask() {
  const start = screen.getByRole("button", { name: "Start Task" });
  await waitFor(() => expect(start.hasAttribute("disabled")).toBe(false));
  await userEvent.click(start);
}

describe("A run of a workflow whose organization isn't the open one", () => {
  beforeEach(() => {
    signInAs(GRACE);
    const [acme] = useOrgTeamStore.getState().orgs;
    useOrgTeamStore.setState({
      orgs: [acme, { ...acme, id: BIRCH, name: "Birch", slug: "birch" }],
      activeOrgID: BIRCH,
      activeTeamID: null,
    });
  });
  afterEach(() => {
    server.events.removeAllListeners();
    signOut();
  });

  it("finds the person's own connection there, and runs with it", async () => {
    const { asked, started } = serveBoth({
      [ORG_ID]: [IN_ACME],
      [BIRCH]: [IN_BIRCH],
    });
    await openRunForm();
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Yours, My key in Acme",
      }),
    ).toBeDefined();
    expect(screen.queryByText(/My key in Birch/)).toBeNull();
    expect(screen.queryByText(/Couldn't load/)).toBeNull();
    await startTask();
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.needed.id).toBe(IN_ACME.id);

    // What the form is about was asked in Acme, all of it.
    const about = asked.filter((each) =>
      /\/(graphs|workspaces|members|shared-credentials)/.test(each),
    );
    expect(about.length).toBeGreaterThan(3);
    expect(about.filter((each) => !each.startsWith(ORG_ID))).toEqual([]);
  });

  it("says who can connect there, and the team's name", async () => {
    const { asked } = serveBoth({ [BIRCH]: [IN_BIRCH] });
    await openRunForm();
    expect(
      await screen.findByText("Design hasn't connected it. Nadia Rahman can."),
    ).toBeDefined();
    const people = asked.filter((each) => each.endsWith("/members"));
    expect(people.length).toBeGreaterThan(1);
    expect(people.filter((each) => !each.startsWith(ORG_ID))).toEqual([]);
  });

  it.each([
    ["key", "api_key", { "API key": "a-key-to-test-with" }],
    [
      "login",
      "user_password",
      { Username: "grace", Password: "a-password-to-test-with" },
    ],
  ])("saves a new %s there, and runs with it", async (_, type, secrets) => {
    const own: Record<string, Own[]> = {};
    const { started } = serveBoth(own);
    await openRunForm({ type });
    await userEvent.click(
      await screen.findByRole("button", { name: "Connect my own Stripe" }),
    );
    await userEvent.click(
      await screen.findByRole("button", {
        name: /^(API Key|Username & password)/,
      }),
    );
    for (const [label, value] of Object.entries({
      Name: "A new one",
      ...secrets,
    }))
      await userEvent.type(await screen.findByLabelText(label), value);
    await userEvent.click(
      screen.getByRole("button", { name: /^(Save|Connect$|Continue)/ }),
    );
    expect(
      await screen.findByRole("button", { name: "Stripe: Yours, A new one" }),
    ).toBeDefined();
    expect(Object.keys(own)).toEqual([ORG_ID]);
    await startTask();
    await waitFor(() => expect(started).toHaveLength(1));
  });

  it("signs in there", async () => {
    const own: Record<string, Own[]> = {};
    serveBoth(own);
    await openRunForm({ provider: "google", type: "oauth2" });
    await userEvent.click(
      await screen.findByRole("button", { name: "Connect my own Google" }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: /^(Sign in|Continue)/ }),
    );
    expect(
      await screen.findByRole("button", { name: "Google: Yours, A new one" }),
    ).toBeDefined();
    expect(Object.keys(own)).toEqual([ORG_ID]);
  });

  it("goes by the open one where that is the workflow's", async () => {
    act(() => useOrgTeamStore.setState({ activeOrgID: ORG_ID }));
    const { asked } = serveBoth({ [ORG_ID]: [IN_ACME] });
    await openRunForm();
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Yours, My key in Acme",
      }),
    ).toBeDefined();
    // Once: nothing is asked a second time for the same place.
    expect(
      asked.filter((each) =>
        each.endsWith("GET /api/integrations/credentials"),
      ),
    ).toHaveLength(1);
  });
});
