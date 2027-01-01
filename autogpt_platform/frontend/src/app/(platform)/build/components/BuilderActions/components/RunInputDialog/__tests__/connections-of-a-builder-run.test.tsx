import userEvent from "@testing-library/user-event";
import { ReactFlowProvider } from "@xyflow/react";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import {
  getPostV1ExecuteGraphAgentMockHandler,
  getPostV1ExecuteGraphAgentResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { DESIGN, ORG_ID } from "@/app/(platform)/teams/__tests__/fixtures";
import { STRIPE } from "@/app/(platform)/teams/[teamId]/__tests__/experts";
import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { server } from "@/mocks/mock-server";
import CredentialsProvider from "@/providers/agent-credentials/credentials-provider";
import { getBuilderHref } from "@/services/org-team/builder";
import {
  cleanup,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import { RunInputDialog } from "../RunInputDialog";

const FIELD = "stripe_api_key_credentials";
const MY_STRIPE = {
  id: "mine-1",
  provider: "stripe",
  type: "api_key",
  title: "Grace's test key",
  is_system: false,
};

interface Args {
  organizationId: string | null;
  teamId: string | null;
  mine?: unknown[];
  shared?: unknown[];
  isRequired?: boolean;
  purpose?: "run" | "schedule";
}

const IN_DESIGN = { organizationId: ORG_ID, teamId: DESIGN.id };

function openRunDialog({
  organizationId,
  teamId,
  mine = [],
  shared = [STRIPE],
  isRequired = true,
  purpose = "run",
}: Args) {
  serveTeam();
  const started: { credentials_inputs?: Record<string, { id: string }> }[] = [];
  const sharedAskedFor: (string | null)[] = [];
  useGraphStore.setState({
    inputSchema: null,
    credentialsInputSchema: {
      type: "object",
      properties: {
        [FIELD]: {
          credentials_provider: ["stripe"],
          credentials_types: ["api_key"],
          title: "Credentials",
          type: "object",
        },
      },
      required: isRequired ? [FIELD] : [],
    },
  });
  server.use(
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json([{ name: "stripe", description: "stripe" }]),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json(mine)),
    http.get("*/api/integrations/shared-credentials", ({ request }) => {
      sharedAskedFor.push(new URL(request.url).searchParams.get("team_id"));
      return HttpResponse.json(shared);
    }),
    getPostV1ExecuteGraphAgentMockHandler(async ({ request }) => {
      started.push((await request.json()) as (typeof started)[number]);
      return getPostV1ExecuteGraphAgentResponseMock({
        id: "builder-run",
        graph_id: "graph-1",
      });
    }),
  );
  const { searchParams } = new URL(
    getBuilderHref({ graphId: "graph-1", organizationId, teamId }),
    "https://platform.test",
  );
  render(
    <NuqsTestingAdapter searchParams={searchParams}>
      <CredentialsProvider>
        <ReactFlowProvider>
          <RunInputDialog
            isOpen
            setIsOpen={vi.fn()}
            purpose={purpose}
            graphID="graph-1"
            graphVersion={1}
          />
        </ReactFlowProvider>
      </CredentialsProvider>
    </NuqsTestingAdapter>,
  );
  return { started, sharedAskedFor };
}

function isOff(name: string) {
  return screen.getByRole("button", { name }).hasAttribute("disabled");
}

beforeEach(() => signInAs(GRACE));
afterEach(() => {
  signOut();
  useGraphStore.getState().reset();
  useNodeStore.setState({ nodes: [] });
});

test("a run of a team's workflow starts on the team's connection, and says whose it is", async () => {
  const { started, sharedAskedFor } = openRunDialog({
    ...IN_DESIGN,
  });

  expect(
    await screen.findByRole("button", {
      name: "Stripe: Design's, Acme payments",
    }),
  ).toBeDefined();
  expect(screen.getByText("It runs with these connections.")).toBeDefined();
  expect(sharedAskedFor).toEqual([DESIGN.id]);

  await userEvent.click(screen.getByRole("button", { name: "Manual Run" }));
  await waitFor(() => expect(started).toHaveLength(1));
  expect(started[0].credentials_inputs?.[FIELD].id).toBe(STRIPE.id);
});

test("a run of a team's workflow can change from the person's own connection to the team's", async () => {
  const { started } = openRunDialog({
    ...IN_DESIGN,
    mine: [MY_STRIPE],
  });

  await userEvent.click(
    await screen.findByRole("button", {
      name: "Stripe: Yours, Grace's test key",
    }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", { name: /Acme payments/ }),
  );
  await screen.findByRole("button", {
    name: "Stripe: Design's, Acme payments",
  });

  await userEvent.click(screen.getByRole("button", { name: "Manual Run" }));
  await waitFor(() => expect(started).toHaveLength(1));
  expect(started[0].credentials_inputs?.[FIELD].id).toBe(STRIPE.id);
});

test("a schedule offers the same connections", async () => {
  openRunDialog({ ...IN_DESIGN, purpose: "schedule" });
  expect(
    await screen.findByText("It runs with these connections."),
  ).toBeDefined();
  await waitFor(() => expect(isOff("Schedule Run")).toBe(false));
});

test.each([
  ["run", "Manual Run"],
  ["schedule", "Schedule Run"],
] as const)(
  "a %s waits for a connection it needs, not for an optional one",
  async (purpose, button) => {
    const missing = { ...IN_DESIGN, shared: [], purpose };
    openRunDialog(missing);
    await screen.findByRole("region", { name: "Stripe" });
    expect(isOff(button)).toBe(true);
    cleanup();

    openRunDialog({ ...missing, isRequired: false });
    await screen.findByRole("region", { name: "Stripe" });
    expect(isOff(button)).toBe(false);
  },
);

test("a schedule of the person's own workflow can start without the credential, as before", async () => {
  openRunDialog({ organizationId: null, teamId: null, purpose: "schedule" });
  await screen.findByText("Credentials");
  await screen.findByRole("button", { name: /^(Add|Connect)/ });
  expect(isOff("Schedule Run")).toBe(false);
});

test("a run of the person's own workflow keeps to their own credentials", async () => {
  const { sharedAskedFor } = openRunDialog({
    organizationId: null,
    teamId: null,
    mine: [MY_STRIPE],
  });

  expect(await screen.findByText("Grace's test key")).toBeDefined();
  expect(screen.getByText("Credentials")).toBeDefined();
  expect(screen.queryByText("It runs with these connections.")).toBeNull();
  expect(sharedAskedFor).toEqual([]);
});
