import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import {
  getGetV1GetSpecificGraphMockHandler200,
  getGetV1GetSpecificGraphResponseMock200,
  getGetV1ListUserGraphsMockHandler200,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import { DESIGN, ORG_ID } from "@/app/(platform)/teams/__tests__/fixtures";
import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import BackendAPI from "@/lib/autogpt-server-api/client";
import { server } from "@/mocks/mock-server";
import CredentialsProvider from "@/providers/agent-credentials/credentials-provider";
import { getBuilderHref } from "@/services/org-team/builder";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";

import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import BuilderPage from "../page";
import { useEdgeStore } from "../stores/edgeStore";
import { useGraphStore } from "../stores/graphStore";
import { useHistoryStore } from "../stores/historyStore";
import { useNodeStore } from "../stores/nodeStore";

// IndexedDB does not exist in happy-dom
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async () => undefined,
      get: async () => undefined,
      delete: async () => undefined,
    },
  },
  cleanupExpiredDrafts: async () => 0,
}));

const LOAD_WAIT = { timeout: 10_000 };
const STEP = "step-1";

const ISSUE_BLOCK: BlockInfo = {
  id: "block-issue",
  name: "Create Issue",
  description: "",
  inputSchema: {
    type: "object",
    properties: {
      credentials: {
        title: "Credentials",
        type: "object",
        credentials_provider: ["github"],
        credentials_types: ["api_key"],
        properties: {
          id: { title: "Id", type: "string" },
          provider: { const: "github", type: "string" },
          type: { const: "api_key", type: "string" },
        },
        required: ["id", "provider", "type"],
      },
    },
    required: ["credentials"],
  },
  outputSchema: { type: "object", properties: { output: { title: "Output" } } },
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: false,
  uiType: "Standard",
};

const keyIn = (organizationID: string) => ({
  id: `key-${organizationID}`,
  provider: "github",
  type: "api_key",
  title: `A key in ${organizationID}`,
});

beforeEach(() => {
  // It only reports a run's progress.
  vi.spyOn(BackendAPI.prototype, "connectWebSocket").mockResolvedValue();
  signInAs(GRACE);
  setTabIntroSeen("build", GRACE.id);
});
afterEach(() => {
  vi.restoreAllMocks();
  signOut();
  useNodeStore.getState().setNodes([]);
  useNodeStore.getState().setNodeCounter(0);
  useEdgeStore.getState().setEdges([]);
  useGraphStore.getState().reset();
  useHistoryStore.getState().clear();
});

test("a step keeps the person's own connection where a link names another organization's workflow", async () => {
  const [acme] = useOrgTeamStore.getState().orgs;
  useOrgTeamStore.setState({
    orgs: [acme, { ...acme, id: "org-birch", name: "Birch", slug: "birch" }],
    activeOrgID: "org-birch",
    activeTeamID: null,
  });
  serveTeam();
  server.use(
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json([{ name: "github", description: "GitHub" }]),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", ({ request }) =>
      HttpResponse.json([keyIn(request.headers.get("X-Org-Id") ?? "")]),
    ),
    getGetV2GetSpecificBlocksMockHandler200([ISSUE_BLOCK]),
    getGetV1ListUserGraphsMockHandler200([]),
    getGetV1GetSpecificGraphMockHandler200(
      getGetV1GetSpecificGraphResponseMock200({
        id: "graph-1",
        version: 1,
        name: "Weekly report",
        user_id: GRACE.id,
        owner_type: "USER",
        organization_id: ORG_ID,
        team_id: DESIGN.id,
        nodes: [
          {
            id: STEP,
            block_id: ISSUE_BLOCK.id,
            input_default: { credentials: keyIn(ORG_ID) },
            metadata: { position: { x: 0, y: 0 } },
            graph_id: "graph-1",
            graph_version: 1,
            input_links: [],
            output_links: [],
          },
        ],
        links: [],
        sub_graphs: [],
        input_schema: { type: "object", properties: {} },
        output_schema: { type: "object", properties: {} },
        credentials_input_schema: { type: "object", properties: {} },
        has_external_trigger: false,
        has_human_in_the_loop: false,
        trigger_setup_info: null,
      }),
    ),
  );
  const href = getBuilderHref({
    graphId: "graph-1",
    graphVersion: 1,
    organizationId: ORG_ID,
    teamId: DESIGN.id,
  });
  render(
    <NuqsTestingAdapter
      searchParams={href.slice(href.indexOf("?"))}
      hasMemory
      resetUrlUpdateQueueOnMount={false}
    >
      <CredentialsProvider>
        <BuilderPage />
      </CredentialsProvider>
    </NuqsTestingAdapter>,
  );
  await waitFor(
    () => expect(useGraphStore.getState().loadedGraph).not.toBeNull(),
    LOAD_WAIT,
  );
  expect(
    await screen.findByText(`A key in ${ORG_ID}`, undefined, LOAD_WAIT),
  ).toBeDefined();
  expect(screen.queryByText(/was removed/)).toBeNull();
  const [step] = useNodeStore.getState().nodes;
  expect(step.data.hardcodedValues).toHaveProperty(
    "credentials.id",
    `key-${ORG_ID}`,
  );
});
