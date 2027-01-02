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
import {
  getPostV1CreateExecutionScheduleMockHandler,
  getPostV1CreateExecutionScheduleResponseMock,
} from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { DESIGN, ORG_ID } from "@/app/(platform)/teams/__tests__/fixtures";
import {
  GOOGLE,
  STRIPE,
} from "@/app/(platform)/teams/[teamId]/__tests__/experts";
import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { server } from "@/mocks/mock-server";
import CredentialsProvider from "@/providers/agent-credentials/credentials-provider";
import { getBuilderHref } from "@/services/org-team/builder";
import { useOrgTeamStore } from "@/services/org-team/store";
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
  /** The same in every organization, or by its id. */
  mine?: unknown[] | Record<string, unknown[]>;
  shared?: unknown[];
  isRequired?: boolean;
  /** The services it can run with, one of them. */
  services?: string[];
  inputSchema?: object;
  purpose?: "run" | "schedule";
}

const IN_DESIGN = { organizationId: ORG_ID, teamId: DESIGN.id };

function openRunDialog({
  organizationId,
  teamId,
  mine = [],
  shared = [STRIPE],
  isRequired = true,
  services = ["stripe"],
  inputSchema,
  purpose = "run",
}: Args) {
  serveTeam();
  const scheduled: { credentials?: Record<string, { id: string }> }[] = [];
  const started: { credentials_inputs?: Record<string, { id: string }> }[] = [];
  const sharedAskedFor: (string | null)[] = [];
  useGraphStore.setState({
    inputSchema: inputSchema ?? null,
    credentialsInputSchema: {
      type: "object",
      properties: {
        [FIELD]: {
          credentials_provider: services,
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
      HttpResponse.json(
        ["stripe", "google", "anthropic"].map((name) => ({
          name,
          description: name,
        })),
      ),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", ({ request }) =>
      HttpResponse.json(
        Array.isArray(mine)
          ? mine
          : (mine[request.headers.get("X-Org-Id") ?? ""] ?? []),
      ),
    ),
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
  server.use(
    getPostV1CreateExecutionScheduleMockHandler(async ({ request }) => {
      scheduled.push((await request.json()) as (typeof scheduled)[number]);
      return getPostV1CreateExecutionScheduleResponseMock();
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
  return { started, scheduled, sharedAskedFor };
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
    await screen.findByRole("menuitem", { name: /^Acme payments/ }),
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

async function schedule() {
  await waitFor(() => expect(isOff("Schedule Run")).toBe(false));
  await userEvent.click(screen.getByRole("button", { name: "Schedule Run" }));
  await userEvent.type(
    await screen.findByLabelText("Schedule Name"),
    "Every morning",
  );
  await userEvent.click(screen.getByRole("button", { name: /^Schedule/ }));
}

test.each([
  [
    "the person's own before the team's",
    [MY_STRIPE],
    "Stripe: Yours, Grace's test key",
    MY_STRIPE.id,
  ],
  [
    "the team's without one",
    [],
    "Anthropic: Design's, Acme payments",
    "anthropic-1",
  ],
])(
  "a run and a schedule open to two services start on %s",
  async (_, mine, name, id) => {
    const either = {
      ...IN_DESIGN,
      services: ["anthropic", "stripe"],
      mine,
      shared: [{ ...STRIPE, id: "anthropic-1", provider: "anthropic" }],
    };
    const { started } = openRunDialog(either);
    await screen.findByRole("button", { name });
    await userEvent.click(screen.getByRole("button", { name: "Manual Run" }));
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.[FIELD].id).toBe(id);
    cleanup();

    const { scheduled } = openRunDialog({ ...either, purpose: "schedule" });
    await screen.findByRole("button", { name });
    await schedule();
    await waitFor(() => expect(scheduled).toHaveLength(1));
    expect(scheduled[0].credentials?.[FIELD].id).toBe(id);
  },
);

const DRIVE = "https://www.googleapis.com/auth/drive.file";
const CHOOSE = "Choose file(s) from Google Drive";
const MY_GOOGLE = {
  id: "mine-2",
  provider: "google",
  type: "oauth2",
  title: GRACE.email,
  username: GRACE.email,
  scopes: [DRIVE],
  is_system: false,
};
const A_FILE = {
  type: "object",
  properties: {
    file: {
      title: "Invoices",
      type: "object",
      format: "google-drive-picker",
      google_drive_picker_config: { multiselect: false, scopes: [DRIVE] },
    },
  },
};

test.each(["run", "schedule"] as const)(
  "a %s picks files with the person's own Google only",
  async (purpose) => {
    const picking = {
      ...IN_DESIGN,
      inputSchema: A_FILE,
      shared: [STRIPE, { ...GOOGLE, scopes: [DRIVE] }],
      purpose,
    };
    openRunDialog({ ...picking, mine: [MY_GOOGLE] });
    // The team's are here by now.
    await screen.findByRole("button", {
      name: "Stripe: Design's, Acme payments",
    });
    expect(await screen.findByRole("button", { name: CHOOSE })).toBeDefined();
    expect(screen.queryByText(/design@acme\.test/)).toBeNull();
    cleanup();

    openRunDialog(picking);
    await screen.findByRole("button", {
      name: "Stripe: Design's, Acme payments",
    });
    expect(
      await screen.findByRole("button", { name: /^(Add|Connect|Sign in)/ }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: CHOOSE })).toBeNull();
  },
);

test("a run of another organization's workflow finds the person's own there", async () => {
  const [acme] = useOrgTeamStore.getState().orgs;
  useOrgTeamStore.setState({
    orgs: [acme, { ...acme, id: "org-birch", name: "Birch", slug: "birch" }],
    activeOrgID: "org-birch",
  });
  const { started } = openRunDialog({
    ...IN_DESIGN,
    shared: [],
    mine: {
      [ORG_ID]: [MY_STRIPE],
      "org-birch": [{ ...MY_STRIPE, id: "birch-1", title: "A key in Birch" }],
    },
  });
  await screen.findByRole("button", {
    name: "Stripe: Yours, Grace's test key",
  });
  await userEvent.click(screen.getByRole("button", { name: "Manual Run" }));
  await waitFor(() => expect(started).toHaveLength(1));
  expect(started[0].credentials_inputs?.[FIELD].id).toBe(MY_STRIPE.id);
});
