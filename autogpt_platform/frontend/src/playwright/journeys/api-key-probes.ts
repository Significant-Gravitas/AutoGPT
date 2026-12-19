import { type APIResponse, expect, type Page } from "@playwright/test";
import {
  type Answer,
  answerOf,
  createReportWorkflow,
  type ExternalAPI,
  farOffCron,
  INVALID_KEY,
  parseJSON,
  schedulesInApp,
  uniqueStamp,
  type Workflow,
} from "./external-api";

// The requests the API key journey sends: what a key without the permission
// tries, what it did before it was revoked, and another user's ids.

const STORE_VALUE_BLOCK_ID = "1ff065e9-88e8-4358-9d82-8dc91f622ba9";

interface Attempt {
  what: string;
  lacks: string;
  send: (api: ExternalAPI) => Promise<APIResponse>;
}

// One request per route the reader key lacks the permission for, across the
// schedules, runs, library, credits, graphs, files, integrations, identity
// and search routers.
export function beyondItsPermissions(
  workflow: Workflow,
  runID: string,
): Attempt[] {
  return [
    {
      what: "creating a schedule",
      lacks: "WRITE_SCHEDULE",
      send: (api) =>
        api.post("/schedules", {
          graph_id: workflow.graphID,
          name: "Not allowed",
          cron: farOffCron(),
          inputs: { topic: "not allowed" },
        }),
    },
    {
      what: "listing schedules",
      lacks: "READ_SCHEDULE",
      send: (api) => api.get("/schedules"),
    },
    {
      what: "stopping the run",
      lacks: "WRITE_RUN",
      send: (api) => api.post(`/runs/${runID}/stop`),
    },
    {
      what: "deleting the run",
      lacks: "WRITE_RUN",
      send: (api) => api.delete(`/runs/${runID}`),
    },
    {
      what: "sharing the run",
      lacks: "SHARE_RUN",
      send: (api) => api.post(`/runs/${runID}/share`),
    },
    {
      what: "favoriting the workflow",
      lacks: "WRITE_LIBRARY",
      send: (api) =>
        api.patch(`/library/agents/${workflow.libraryAgentID}`, {
          is_favorite: true,
        }),
    },
    {
      what: "reading the credit balance",
      lacks: "READ_CREDITS",
      send: (api) => api.get("/credits"),
    },
    {
      what: "listing graphs",
      lacks: "READ_GRAPH",
      send: (api) => api.get("/graphs"),
    },
    {
      what: "listing files",
      lacks: "READ_FILES",
      send: (api) => api.get("/files"),
    },
    {
      what: "listing credentials",
      lacks: "READ_INTEGRATIONS",
      send: (api) => api.get("/integrations/credentials"),
    },
    {
      what: "reading who the key is",
      lacks: "IDENTITY",
      send: (api) => api.get("/me"),
    },
    {
      what: "searching workspace files",
      lacks: "READ_FILES",
      send: (api) =>
        api.get("/search", {
          query: "report",
          content_types: "WORKSPACE_FILE",
        }),
    },
  ];
}

export interface Call {
  what: string;
  /** MCP answers a refused credential in its own shape, not v2's. */
  mcp?: boolean;
  send: (api: ExternalAPI) => Promise<Answer>;
}

/**
 * Checks a call with a revoked key was refused as one: a 401, in v2's error
 * shape for REST, as MCP answers in its own. A 429 from the limit on
 * unauthenticated calls is no refusal of the key, so it fails here too.
 */
export function expectRefusedAsRevoked(call: Call, answer: Answer) {
  expect(
    answer.status,
    `${call.what} should be refused once the key is revoked: ${answer.body.slice(0, 200)}`,
  ).toBe(401);
  if (call.mcp) return;
  expect(
    parseJSON(answer.body),
    `${call.what} should answer in the API's error shape`,
  ).toEqual(INVALID_KEY);
}

export function runningIt(workflow: Workflow): Call {
  return {
    what: "running the workflow",
    send: async (api) =>
      answerOf(
        await api.post(`/library/agents/${workflow.libraryAgentID}/runs`, {
          inputs: { topic: "after the revoke" },
        }),
      ),
  };
}

// Each read the reader key made, on the library, runs and MCP routers.
export function routesRead(workflow: Workflow, runID: string): Call[] {
  return [
    {
      what: "listing workflows",
      send: async (api) => answerOf(await api.get("/library/agents")),
    },
    {
      what: "reading the workflow",
      send: async (api) =>
        answerOf(await api.get(`/library/agents/${workflow.libraryAgentID}`)),
    },
    {
      what: "listing runs",
      send: async (api) =>
        answerOf(await api.get("/runs", { graph_id: workflow.graphID })),
    },
    {
      what: "reading the run",
      send: async (api) => answerOf(await api.get(`/runs/${runID}`)),
    },
    {
      what: "listing MCP tools",
      mcp: true,
      send: (api) => api.mcp("tools/list"),
    },
  ];
}

export interface TheirWork {
  workflow: Workflow;
  runID: string;
  scheduleID: string;
  topic: string;
}

// Another user's workflow, a finished run of it and a schedule, made in their
// own session. The workflow goes into `theirWorkflows`, whose schedules their
// teardown deletes.
export async function someoneElsesWork(
  page: Page,
  theirWorkflows: Workflow[],
): Promise<TheirWork> {
  const workflow = await createReportWorkflow(page, "Journey their workflow");
  theirWorkflows.push(workflow);
  const topic = `their topic ${uniqueStamp()}`;
  const started = await page.request.post(
    `/api/proxy/api/internal/graphs/${workflow.graphID}/execute/${workflow.version}`,
    { data: { inputs: { topic }, credentials_inputs: {} } },
  );
  expect(started.ok(), `starting their run: ${started.status()}`).toBe(true);
  const runID = ((await started.json()) as { id: string }).id;
  await expect
    .poll(async () => (await theirRun(page, workflow, runID)).status, {
      message: "their run should complete",
      timeout: 60_000,
    })
    .toBe("COMPLETED");
  const scheduled = await page.request.post(
    `/api/proxy/api/internal/graphs/${workflow.graphID}/schedules`,
    {
      data: {
        name: `Their schedule ${uniqueStamp()}`,
        cron: farOffCron(),
        inputs: { topic },
        timezone: "UTC",
      },
    },
  );
  expect(
    scheduled.ok(),
    `scheduling their workflow: ${scheduled.status()}`,
  ).toBe(true);
  const scheduleID = ((await scheduled.json()) as { id: string }).id;
  return { workflow, runID, scheduleID, topic };
}

// The routes probed with their ids:
// - a Library entry's read, update, run, fork, credentials and removal;
// - a graph's read, versions, Library entry, blocks, new version, active
//   version and settings;
// - a run's read, stop, share, unshare and deletion;
// - a schedule made on their graph, and their schedule's deletion.
// Not probed yet: a graph's credentials, run reviews, a preset or webhook
// trigger made on their graph, and a graph's marketplace listing.
// Each must answer 404: whether something exists elsewhere is not the key's
// business. The inputs sent are the journey's own, so no answer can echo
// theirs back.
export function byTheirIDs({ workflow, runID, scheduleID }: TheirWork) {
  const topic = "a probe";
  const agent = `/library/agents/${workflow.libraryAgentID}`;
  const graph = `/graphs/${workflow.graphID}`;
  const run = `/runs/${runID}`;
  const probes: { what: string; send: Attempt["send"] }[] = [
    { what: "reading their workflow", send: (api) => api.get(agent) },
    {
      what: "favoriting their workflow",
      send: (api) => api.patch(agent, { is_favorite: true }),
    },
    {
      what: "running their workflow",
      send: (api) => api.post(`${agent}/runs`, { inputs: { topic } }),
    },
    {
      what: "forking their workflow",
      send: (api) => api.post(`${agent}/fork`),
    },
    {
      what: "reading their workflow's credentials",
      send: (api) => api.get(`${agent}/credentials`),
    },
    { what: "removing their workflow", send: (api) => api.delete(agent) },
    { what: "reading their graph", send: (api) => api.get(graph) },
    {
      what: "listing their graph's versions",
      send: (api) => api.get(`${graph}/versions`),
    },
    {
      what: "reading their graph's Library entry",
      send: (api) => api.get(`${graph}/library-agent`),
    },
    {
      what: "listing their graph's blocks",
      send: (api) => api.get(`${graph}/blocks`),
    },
    {
      what: "saving a new version of their graph",
      send: (api) =>
        api.put(graph, {
          name: "Not theirs to change",
          nodes: [
            {
              id: "store",
              block_id: STORE_VALUE_BLOCK_ID,
              input_default: { input: "changed" },
            },
          ],
          links: [],
        }),
    },
    {
      what: "choosing their graph's active version",
      send: (api) =>
        api.put(`${graph}/versions/active`, {
          active_graph_version: workflow.version,
        }),
    },
    {
      what: "changing their graph's settings",
      send: (api) =>
        api.patch(`${graph}/settings`, { human_in_the_loop_safe_mode: false }),
    },
    { what: "reading their run", send: (api) => api.get(run) },
    { what: "stopping their run", send: (api) => api.post(`${run}/stop`) },
    { what: "sharing their run", send: (api) => api.post(`${run}/share`) },
    {
      what: "unsharing their run",
      send: (api) => api.delete(`${run}/share`),
    },
    { what: "deleting their run", send: (api) => api.delete(run) },
    {
      what: "scheduling their workflow",
      send: (api) =>
        api.post("/schedules", {
          graph_id: workflow.graphID,
          name: "Not theirs to schedule",
          cron: farOffCron(),
          inputs: { topic },
        }),
    },
    {
      what: "deleting their schedule",
      send: (api) => api.delete(`/schedules/${scheduleID}`),
    },
  ];
  return probes;
}

// What the other user sees of their own work afterwards: all of it, as it was.
export async function expectUntouched(page: Page, theirs: TheirWork) {
  const run = await theirRun(page, theirs.workflow, theirs.runID);
  expect(run.status, "their run should still be there, completed").toBe(
    "COMPLETED",
  );
  expect(run.is_shared ?? false, "their run should not be shared").toBe(false);
  const runs = await page.request.get(
    `/api/proxy/api/internal/graphs/${theirs.workflow.graphID}/executions`,
  );
  expect(runs.ok(), `listing their runs: ${runs.status()}`).toBe(true);
  expect(
    ((await runs.json()) as { executions: { id: string }[] }).executions.map(
      (listed) => listed.id,
    ),
    "their workflow should have no run but theirs",
  ).toEqual([theirs.runID]);
  expect(
    (await schedulesInApp(page, theirs.workflow)).map((s) => s.id),
    "their schedule should still be there",
  ).toEqual([theirs.scheduleID]);
  const entry = await page.request.get(
    `/api/proxy/api/internal/library/agents/${theirs.workflow.libraryAgentID}`,
  );
  expect(entry.ok(), `reading their Library entry: ${entry.status()}`).toBe(
    true,
  );
  expect(
    (await entry.json()) as { is_favorite: boolean },
    "their workflow should be unchanged",
  ).toMatchObject({ is_favorite: false });
  const versions = await page.request.get(
    `/api/proxy/api/internal/graphs/${theirs.workflow.graphID}/versions`,
  );
  expect(
    versions.ok(),
    `listing their graph's versions: ${versions.status()}`,
  ).toBe(true);
  expect(
    ((await versions.json()) as { version: number }[]).map((v) => v.version),
    "their graph should have no new version",
  ).toEqual([theirs.workflow.version]);
}

async function theirRun(page: Page, workflow: Workflow, runID: string) {
  const response = await page.request.get(
    `/api/proxy/api/internal/graphs/${workflow.graphID}/executions/${runID}`,
  );
  expect(response.ok(), `reading their run: ${response.status()}`).toBe(true);
  return (await response.json()) as { status: string; is_shared?: boolean };
}
