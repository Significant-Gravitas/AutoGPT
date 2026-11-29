import { randomBytes, randomInt } from "crypto";
import {
  type APIRequestContext,
  type APIResponse,
  expect,
  type Page,
  type Response,
} from "@playwright/test";
import { createUniqueAgentName } from "../pages/build.page";
import { backendURL } from "./backend";
import { isLocalStack } from "./journey-user";

// The external API as an integrator calls it: v2, on the backend itself, with
// a key made in Settings and no session.

const AGENT_INPUT_BLOCK_ID = "c0a8e994-ebf1-4a9c-a4d8-89d09c86741b";
const FILL_TEXT_TEMPLATE_BLOCK_ID = "db7d8f02-2f44-4c55-ab7a-eae0941f0c30";
const AGENT_OUTPUT_BLOCK_ID = "363ae599-353e-4804-937e-b2ee3cef3da4";

export const OUTPUT_NAME = "report";
const RUN_ENDED = /^(COMPLETED|FAILED|TERMINATED)$/;
// A year away: nothing a journey schedules fires while it runs.
export const YEARLY = "0 3 1 1 *";
const MCP_PROTOCOL_VERSION = "2025-06-18";

/** The permissions the journey picks, and what the Settings form calls them. */
const LABELS = {
  READ_LIBRARY: "Read Library",
  WRITE_LIBRARY: "Write Library",
  RUN_AGENT: "Run Agent",
  READ_RUN: "Read Run",
  WRITE_RUN: "Write Run",
  SHARE_RUN: "Share Run",
  READ_SCHEDULE: "Read Schedule",
  WRITE_SCHEDULE: "Write Schedule",
  READ_GRAPH: "Read Graph",
  WRITE_GRAPH: "Write Graph",
  READ_INTEGRATIONS: "Read Integrations",
} as const;

export type Scope = keyof typeof LABELS;

export function labelOf(scope: Scope) {
  return LABELS[scope];
}

export interface APIKey {
  id: string;
  name: string;
  secret: string;
  scopes: Scope[];
}

export interface Workflow {
  name: string;
  graphID: string;
  version: number;
  libraryAgentID: string;
}

export interface Run {
  id: string;
  graph_id: string;
  status: string;
  inputs: Record<string, unknown> | null;
  outputs?: Record<string, unknown[]> | null;
}

interface ListPage<T> {
  items: T[];
  total_count: number | null;
}

interface MCPContent {
  type: string;
  text?: string;
}

export interface MCPTool {
  name: string;
  _meta?: { required_scopes?: string[] };
}

interface MCPReply {
  result?: {
    tools?: MCPTool[];
    content?: MCPContent[];
    isError?: boolean;
  };
  error?: { message: string };
}

/** What the workflow writes for a topic. */
export function report(topic: string) {
  return `Report on ${topic}`;
}

export function uniqueStamp() {
  return `${Date.now()}-${randomBytes(3).toString("hex")}`;
}

/**
 * Makes a key in Settings as a person does, with exactly `scopes` checked,
 * and returns it with the secret the dialog shows once.
 */
export async function createKeyInSettings(
  page: Page,
  prefix: string,
  scopes: Scope[],
): Promise<APIKey> {
  const name = `${prefix} ${uniqueStamp()}`;
  await openAPIKeys(page);
  // The header renders a compact and a full-size button, one per breakpoint.
  await page
    .getByRole("button", { name: "Create Key", exact: true })
    .filter({ visible: true })
    .click();
  const form = page.getByRole("dialog", { name: "Create API key" });
  await form.getByLabel("Name", { exact: true }).fill(name);
  for (const scope of scopes) {
    const box = form.getByRole("checkbox", {
      name: LABELS[scope],
      exact: true,
    });
    await box.click();
    await expect(box).toHaveAttribute("aria-checked", "true");
  }
  await expect(
    form.getByRole("checkbox", { checked: true }),
    "only the permissions picked should be checked",
  ).toHaveCount(scopes.length);

  const [response] = await Promise.all([
    page.waitForResponse(isKeyCreate),
    form.getByRole("button", { name: "Create Key", exact: true }).click(),
  ]);
  expect(response.status(), `creating ${name}`).toBe(200);
  const created = (await response.json()) as {
    api_key: { id: string; scopes: string[] };
  };
  expect(
    [...created.api_key.scopes].sort(),
    "the key should hold exactly the permissions picked",
  ).toEqual([...scopes].sort());

  const shown = page.getByRole("dialog", { name: "Your new API key" });
  const secret = ((await shown.locator("code").textContent()) ?? "").trim();
  expect(secret, "the dialog should show the new key").not.toBe("");
  // The header's X and the footer button are both "Close".
  await shown
    .getByRole("button", { name: "Close", exact: true })
    .first()
    .click();
  await expect(shown).toBeHidden();
  await expect(deleteButton(page, name)).toBeVisible();
  return { id: created.api_key.id, name, secret, scopes };
}

/**
 * Revokes the key in Settings, and returns once the app's revoke has answered:
 * from then on, the key should be refused.
 */
export async function revokeKeyInSettings(page: Page, key: APIKey) {
  await openAPIKeys(page);
  await deleteButton(page, key.name).click();
  const confirm = page.getByRole("dialog", { name: "Revoke API key?" });
  const [response] = await Promise.all([
    page.waitForResponse(
      (candidate) =>
        candidate.request().method() === "DELETE" &&
        new URL(candidate.url()).pathname ===
          `/api/proxy/api/api-keys/${key.id}`,
    ),
    confirm.getByRole("button", { name: "Revoke key", exact: true }).click(),
  ]);
  expect(response.status(), `revoking ${key.name}`).toBe(200);
}

export async function openAPIKeys(page: Page) {
  await Promise.all([
    page.waitForResponse(isKeyList),
    page.goto("/settings/api-keys"),
  ]);
}

export function deleteButton(page: Page, name: string) {
  return page.getByRole("button", { name: `Delete ${name}`, exact: true });
}

/** The key's details as Settings shows them: its permissions, and whether it
 * has been used. */
export async function keyDetailsInSettings(page: Page, key: APIKey) {
  await openAPIKeys(page);
  await page
    .getByRole("button", { name: `View details for ${key.name}`, exact: true })
    .click();
  const details = page.getByRole("dialog", { name: key.name, exact: true });
  await expect(details.getByText("Last used", { exact: true })).toBeVisible();
  const scopes = (await details.getByRole("listitem").allInnerTexts()).map(
    (scope) => scope.trim(),
  );
  const used =
    (await details.getByText("Never used", { exact: true }).count()) === 0;
  await page.keyboard.press("Escape");
  await expect(details).toBeHidden();
  return { scopes: scopes.sort(), used };
}

/**
 * The external API (v2) with one key, called as an integrator does: straight
 * to the backend, the key in `X-API-Key`, or as a bearer token for MCP.
 */
export class ExternalAPI {
  constructor(
    private readonly request: APIRequestContext,
    readonly key: APIKey,
  ) {}

  get(path: string, params?: Record<string, string>) {
    return this.request.get(v2(path), { headers: this.withKey(), params });
  }

  post(path: string, data: Record<string, unknown> = {}) {
    return this.request.post(v2(path), { headers: this.withKey(), data });
  }

  put(path: string, data: Record<string, unknown>) {
    return this.request.put(v2(path), { headers: this.withKey(), data });
  }

  patch(path: string, data: Record<string, unknown>) {
    return this.request.patch(v2(path), { headers: this.withKey(), data });
  }

  delete(path: string) {
    return this.request.delete(v2(path), { headers: this.withKey() });
  }

  /** The items of a list endpoint's first page. */
  async list<T extends { id: string }>(
    path: string,
    params?: Record<string, string>,
  ): Promise<T[]> {
    const response = await this.get(path, { limit: "100", ...params });
    expect(response.status(), `GET ${path}: ${await response.text()}`).toBe(
      200,
    );
    return ((await response.json()) as ListPage<T>).items;
  }

  /** One JSON-RPC call to the MCP server (stateless Streamable HTTP). */
  async mcp(method: string, params: Record<string, unknown> = {}) {
    const response = await this.request.post(v2("/mcp/"), {
      headers: {
        Authorization: `Bearer ${this.key.secret}`,
        Accept: "application/json, text/event-stream",
        "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        ...ownClientAddress(),
      },
      data: { jsonrpc: "2.0", id: 1, method, params },
    });
    return {
      status: response.status(),
      reply: readMCPReply(await response.text()),
    };
  }

  private withKey() {
    return { "X-API-Key": this.key.secret, ...ownClientAddress() };
  }
}

/** The text of an MCP tool call's result. */
export function toolText(reply: MCPReply | null) {
  return (reply?.result?.content ?? [])
    .map((part) => part.text ?? "")
    .join("\n");
}

export function listedTools(reply: MCPReply | null) {
  return reply?.result?.tools ?? [];
}

export function toolFailed(reply: MCPReply | null) {
  return reply?.result?.isError === true || reply?.error !== undefined;
}

export async function startRun(
  api: ExternalAPI,
  workflow: Workflow,
  topic: string,
): Promise<Run> {
  const response = await api.post(
    `/library/agents/${workflow.libraryAgentID}/runs`,
    { inputs: { topic } },
  );
  expect(
    response.status(),
    `starting a run with the key: ${await response.text()}`,
  ).toBe(202);
  return (await response.json()) as Run;
}

export async function readRun(api: ExternalAPI, runID: string): Promise<Run> {
  const response = await api.get(`/runs/${runID}`);
  expect(
    response.status(),
    `reading run ${runID}: ${await response.text()}`,
  ).toBe(200);
  return (await response.json()) as Run;
}

/** Polls the run until it ends, the way an integrator waits for one. */
export async function waitForRunToEnd(api: ExternalAPI, runID: string) {
  await expect
    .poll(async () => (await readRun(api, runID)).status, {
      message: "the run should end",
      timeout: 60_000,
    })
    .toMatch(RUN_ENDED);
  return readRun(api, runID);
}

/**
 * Checks a refusal is in the API's one error shape: the status, its stable
 * code, and a message that says why. Never a 500.
 */
export async function expectRefusal(
  response: APIResponse,
  expected: { status: number; code: string; says: string },
  what: string,
) {
  const text = await response.text();
  expect(response.status(), `${what}: ${text.slice(0, 300)}`).toBe(
    expected.status,
  );
  expect(
    parseJSON(text),
    `${what} should answer in the API's error shape`,
  ).toEqual({
    error: {
      code: expected.code,
      message: expect.stringContaining(expected.says),
      details: null,
    },
  });
}

/** Saves "Topic → Fill Text Template → report" as the builder does, so it is
 * in the user's Library. It needs no model and no credentials. */
export async function createReportWorkflow(
  page: Page,
  prefix: string,
): Promise<Workflow> {
  const name = createUniqueAgentName(prefix);
  const saved = await page.request.post("/api/proxy/api/graphs", {
    data: {
      source: "builder",
      graph: {
        name,
        description: "Writes a report on a topic, for the API key journey",
        is_active: true,
        nodes: [
          node("topic", AGENT_INPUT_BLOCK_ID, { name: "topic" }, 0),
          node(
            "compose",
            FILL_TEXT_TEMPLATE_BLOCK_ID,
            { format: "Report on {{topic}}", values: {} },
            1,
          ),
          node(OUTPUT_NAME, AGENT_OUTPUT_BLOCK_ID, { name: OUTPUT_NAME }, 2),
        ],
        links: [
          link("topic", "result", "compose", "values_#_topic"),
          link("compose", "output", OUTPUT_NAME, "value"),
        ],
      },
    },
  });
  expect(
    saved.ok(),
    `saving ${name}: ${saved.status()} ${await saved.text()}`,
  ).toBe(true);
  const graph = (await saved.json()) as { id: string; version: number };
  const entry = await page.request.get(
    `/api/proxy/api/library/agents/by-graph/${graph.id}`,
  );
  expect(entry.ok(), `reading ${name}'s Library entry: ${entry.status()}`).toBe(
    true,
  );
  return {
    name,
    graphID: graph.id,
    version: graph.version,
    libraryAgentID: ((await entry.json()) as { id: string }).id,
  };
}

/** Deletes every schedule the signed-in user has, and returns what failed. */
export async function deleteEverySchedule(page: Page) {
  const listed = await page.request.get("/api/proxy/api/schedules");
  if (!listed.ok()) return [`listing schedules: ${listed.status()}`];
  const failures: string[] = [];
  for (const schedule of (await listed.json()) as { id: string }[]) {
    const response = await page.request.delete(
      `/api/proxy/api/schedules/${schedule.id}`,
    );
    if (!response.ok()) {
      failures.push(`deleting schedule ${schedule.id}: ${response.status()}`);
    }
  }
  return failures;
}

/** The workflow's schedules, as the app itself reads them. */
export async function schedulesInApp(page: Page, workflow: Workflow) {
  const response = await page.request.get(
    `/api/proxy/api/graphs/${workflow.graphID}/schedules`,
  );
  expect(response.ok(), `listing schedules: ${response.status()}`).toBe(true);
  return (await response.json()) as { id: string; name: string }[];
}

interface HomeDashboard {
  upcoming_tasks: { id: string }[];
  schedules_unavailable?: boolean;
}

// Home gives the scheduler 5 s, then says its schedules are unavailable
// rather than listing none: no answer about them either way.
const NO_ANSWER = /^Home (couldn't|answered|failed)/;

/**
 * Whether Home's dashboard lists the schedule as coming up: "listed", "not
 * listed", or why it gave no answer. Never throws, so it can be polled.
 */
export async function comingUpOnHome(page: Page, scheduleID: string) {
  try {
    const response = await page.request.get("/api/proxy/api/home", {
      timeout: 15_000,
    });
    if (!response.ok()) return `Home answered ${response.status()}`;
    const home = (await response.json()) as HomeDashboard;
    if (home.schedules_unavailable) return "Home couldn't reach the scheduler";
    return home.upcoming_tasks.some((task) => task.id === scheduleID)
      ? "listed"
      : "not listed";
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return `Home failed: ${message.split("\n")[0]}`;
  }
}

/** Polls past any read of Home that gave no answer, and returns the first
 * that did. */
export async function homeSays(page: Page, scheduleID: string) {
  let answer = "";
  await expect
    .poll(async () => (answer = await comingUpOnHome(page, scheduleID)), {
      message: "Home's dashboard should answer about its schedules",
      timeout: 30_000,
    })
    .not.toMatch(NO_ANSWER);
  return answer;
}

/** Opens Home and returns its "Now & next" tile, drawn from a read that heard
 * from the scheduler. */
export async function openNowAndNext(page: Page) {
  await expect(async () => {
    const [dashboard] = await Promise.all([
      page.waitForResponse(isHomeRead, { timeout: 30_000 }),
      page.goto("/home"),
    ]);
    expect(dashboard.status(), "reading Home's dashboard").toBe(200);
    const home = (await dashboard.json()) as HomeDashboard;
    expect(
      home.schedules_unavailable ?? false,
      "Home should hear from the scheduler",
    ).toBe(false);
  }).toPass({ timeout: 60_000 });
  const tile = page.getByRole("region", { name: "Now & next", exact: true });
  await expect(tile).toBeVisible();
  return tile;
}

function node(
  id: string,
  blockID: string,
  input: Record<string, unknown>,
  column: number,
) {
  return {
    id,
    block_id: blockID,
    input_default: input,
    metadata: { position: { x: column * 400, y: 0 } },
    input_links: [],
    output_links: [],
  };
}

function link(source: string, output: string, sink: string, input: string) {
  return {
    source_id: source,
    source_name: output,
    sink_id: sink,
    sink_name: input,
  };
}

function v2(path: string) {
  return `${backendURL()}/api/v2${path}`;
}

// The external API lets 5 unauthenticated calls a minute through per client
// address, and a revoked key's calls are unauthenticated. On a local or CI
// stack every journey comes from one address, and the backend reads the
// client from X-Forwarded-For (TRUSTED_PROXY_COUNT, 3 by default), so each
// call claims its own, as sign-ups do (authHeaders). A deployed stack's
// proxies append the real address, and the cap applies as usual.
function ownClientAddress(): Record<string, string> {
  if (!isLocalStack()) return {};
  const client = `10.${randomInt(256)}.${randomInt(256)}.${randomInt(1, 255)}`;
  return { "X-Forwarded-For": `${client}, 10.0.0.1, 10.0.0.2` };
}

// A stateless MCP answer is one JSON-RPC message, as an SSE event or as JSON.
function readMCPReply(body: string): MCPReply | null {
  const events = body
    .split(/\r?\n/)
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice("data:".length).trim());
  for (const payload of events.length > 0 ? events : [body]) {
    const message = parseJSON(payload);
    if (isReply(message)) return message;
  }
  return null;
}

function isReply(message: unknown): message is MCPReply {
  return (
    typeof message === "object" &&
    message !== null &&
    ("result" in message || "error" in message)
  );
}

function parseJSON(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function isKeyCreate(response: Response) {
  return (
    response.request().method() === "POST" &&
    new URL(response.url()).pathname === "/api/proxy/api/api-keys"
  );
}

function isKeyList(response: Response) {
  return (
    response.request().method() === "GET" &&
    new URL(response.url()).pathname === "/api/proxy/api/api-keys"
  );
}

function isHomeRead(response: Response) {
  return (
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.endsWith("/api/home")
  );
}
