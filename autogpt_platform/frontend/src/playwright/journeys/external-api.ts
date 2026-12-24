import { randomBytes } from "crypto";
import {
  type APIRequestContext,
  type APIResponse,
  expect,
  type Page,
  type Response,
  test,
} from "@playwright/test";
import { createUniqueAgentName } from "../pages/build.page";
import { backendURL } from "./backend";
import {
  isJourneyKeyName,
  leftoverJourneyKeys,
  type ListedKey,
} from "./journey-keys";
import {
  isLoopbackHost,
  randomClientAddress,
  reusesJourneyAccount,
} from "./journey-user";

// The external API as an integrator calls it: v2, on the backend itself, with
// a key made in Settings and no session.

const AGENT_INPUT_BLOCK_ID = "c0a8e994-ebf1-4a9c-a4d8-89d09c86741b";
const FILL_TEXT_TEMPLATE_BLOCK_ID = "db7d8f02-2f44-4c55-ab7a-eae0941f0c30";
const AGENT_OUTPUT_BLOCK_ID = "363ae599-353e-4804-937e-b2ee3cef3da4";

export const OUTPUT_NAME = "report";
const RUN_ENDED = /^(COMPLETED|FAILED|TERMINATED)$/;
const MCP_PROTOCOL_VERSION = "2025-06-18";

/** What a REST call with a revoked key answers, in the v2 error shape. */
export const INVALID_KEY = {
  error: { code: "unauthorized", message: "Invalid API key", details: null },
};

/**
 * A yearly cron at 03:00 UTC on the 1st of the month half a year on, to
 * schedule in UTC: its next run is months away whenever the journey runs, so
 * nothing it schedules fires while it does.
 */
export function farOffCron(now = new Date()) {
  return `0 3 1 ${((now.getUTCMonth() + 6) % 12) + 1} *`;
}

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

/** A key the app made, recorded as soon as it answered, to revoke at
 * teardown. */
export interface MadeKey {
  id: string;
  name: string;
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
  is_shared: boolean;
  inputs: Record<string, unknown> | null;
  outputs?: Record<string, unknown[]> | null;
}

/** What a call answered: enough to judge it and to pace the next one. */
export interface Answer {
  status: number;
  headers: Record<string, string>;
  body: string;
}

interface ListPage<T> {
  items: T[];
  next_cursor: string | null;
  total_count: number | null;
}

// The most v2 serves a page, and the most pages a read follows: 2,000 items
// at most, well within the API's 200 calls a minute per user.
const LIST_PAGE_SIZE = 100;
const LIST_PAGES = 20;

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
 * and returns it with the secret the dialog shows once. The key goes into
 * `made` as soon as the app has made it, so teardown can revoke it even when
 * a later step fails.
 */
export async function createKeyInSettings(
  page: Page,
  prefix: string,
  scopes: Scope[],
  made: MadeKey[],
): Promise<APIKey> {
  const name = `${prefix} ${uniqueStamp()}`;
  // The leftover sweep revokes only keys named this way.
  expect(isJourneyKeyName(name), `a journey key's name: ${name}`).toBe(true);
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
  made.push({ id: created.api_key.id, name });
  expect(
    [...created.api_key.scopes].sort(),
    "the key should hold exactly the permissions picked",
  ).toEqual([...scopes].sort());

  const shown = page.getByRole("dialog", { name: "Your new API key" });
  const secret = ((await shown.locator("code").textContent()) ?? "").trim();
  expect(secret, "the dialog should show the new key").not.toBe("");
  // The footer's Close: the header's X is called Close too.
  await shown
    .getByRole("button", { name: "Close", exact: true })
    .and(page.locator(':not([data-slot="dialog-close"])'))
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

/** Revokes each key through the app, and returns what failed. Revoking a key
 * that is revoked already is fine. */
export async function revokeKeys(page: Page, keys: MadeKey[]) {
  const failures: string[] = [];
  for (const key of keys) {
    await attempt(failures, `revoking ${key.name}`, () =>
      page.request.delete(`/api/proxy/api/api-keys/${key.id}`),
    );
  }
  return failures;
}

// Older than any test still running on the same account.
const LEFTOVER_KEY_AGE_MS = 60 * 60 * 1000;

/**
 * On an account the journey reuses, revokes the keys an earlier run of it
 * left live, as one whose runner was killed before its teardown does: only
 * keys a journey named (`isJourneyKeyName`), so none a person made, and only
 * those over an hour old, so none of a test running beside this one.
 * Returns what failed.
 */
export async function revokeLeftoverKeys(page: Page) {
  if (!reusesJourneyAccount()) return [];
  const failures: string[] = [];
  const listed = await attempt(failures, "listing API keys", () =>
    page.request.get("/api/proxy/api/api-keys"),
  );
  if (!listed) return failures;
  let keys: ListedKey[];
  try {
    keys = (await listed.json()) as typeof keys;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return [...failures, `reading API keys: ${message.split("\n")[0]}`];
  }
  const leftovers = leftoverJourneyKeys(keys, Date.now(), LEFTOVER_KEY_AGE_MS);
  return [...failures, ...(await revokeKeys(page, leftovers))];
}

/**
 * Sends one teardown request and records a refusal or an error in
 * `failures` instead of throwing, so the requests after it still go.
 */
async function attempt(
  failures: string[],
  what: string,
  send: () => Promise<APIResponse>,
) {
  try {
    const response = await send();
    if (!response.ok()) failures.push(`${what}: ${response.status()}`);
    return response.ok() ? response : null;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    failures.push(`${what}: ${message.split("\n")[0]}`);
    return null;
  }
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

// One try at opening a key's details, or at reading its permissions, waits
// this long at each step, all of them within DETAILS_WITHIN_MS.
const DETAILS_TRY_MS = 2_000;
const DETAILS_WITHIN_MS = 15_000;

/** The key's details as Settings shows them: its permissions, and whether it
 * has been used. */
export async function keyDetailsInSettings(page: Page, key: APIKey) {
  await openAPIKeys(page);
  const viewDetails = page.getByRole("button", {
    name: `View details for ${key.name}`,
    exact: true,
  });
  const details = page.getByRole("dialog", { name: key.name, exact: true });
  // A click that lands while the key list renders again is lost, so the
  // button is clicked until the dialog shows. A click only ever opens it,
  // and none is made once it shows.
  await expect(async () => {
    if (!(await details.isVisible()))
      await viewDetails.click({ timeout: DETAILS_TRY_MS });
    await expect(details).toBeVisible({ timeout: DETAILS_TRY_MS });
  }).toPass({ timeout: DETAILS_WITHIN_MS });
  await expect(details.getByText("Last used", { exact: true })).toBeVisible();
  // Reading the permissions doesn't wait for them, and while the dialog
  // opens they can read as none. Read until they show, or until the dialog
  // says the key has none.
  const noScopes = details.getByText("No scopes", { exact: true });
  let scopes: string[] = [];
  await expect(async () => {
    scopes = (await details.getByRole("listitem").allInnerTexts()).map(
      (scope) => scope.trim(),
    );
    expect(
      scopes.length > 0 || (await noScopes.isVisible()),
      "the dialog should list the key's permissions, or say it has none",
    ).toBe(true);
  }).toPass({ timeout: DETAILS_WITHIN_MS });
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

  /**
   * The items of a list endpoint, following `next_cursor` for up to
   * `LIST_PAGES` pages: an account the journey reuses can hold more than one.
   * More pages than that fail, as a partial list could hide what a check
   * looks for.
   */
  async list<T extends { id: string }>(
    path: string,
    params?: Record<string, string>,
  ): Promise<T[]> {
    const items: T[] = [];
    let cursor: string | null = null;
    for (let fetched = 0; fetched < LIST_PAGES; fetched += 1) {
      const response = await this.get(path, {
        limit: String(LIST_PAGE_SIZE),
        ...params,
        ...(cursor ? { cursor } : {}),
      });
      expect(response.status(), `GET ${path}: ${await response.text()}`).toBe(
        200,
      );
      const listed = (await response.json()) as ListPage<T>;
      items.push(...listed.items);
      cursor = listed.next_cursor;
      if (!cursor) break;
    }
    expect(
      cursor,
      `GET ${path} has more than ${LIST_PAGES} pages of results, which the journey doesn't read`,
    ).toBeNull();
    return items;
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
    const answer = await answerOf(response);
    return { ...answer, reply: readMCPReply(answer.body) };
  }

  private withKey() {
    return { "X-API-Key": this.key.secret, ...ownClientAddress() };
  }
}

export async function answerOf(response: APIResponse): Promise<Answer> {
  return {
    status: response.status(),
    headers: response.headers(),
    body: await response.text(),
  };
}

/**
 * Paces calls the API answers as unauthenticated, a revoked key's included.
 * v2 lets 5 a minute through per client address, and says where the caller
 * stands in X-RateLimit-Remaining and X-RateLimit-Reset. Once an answer leaves
 * none, the next call waits for the window to roll over: the back-off the API
 * asks of an integrator. That never happens where each call claims an address
 * of its own (`spreadsClientAddresses`). A 429 is never taken as a refusal.
 */
export class UnauthenticatedPace {
  private remaining = Number.POSITIVE_INFINITY;
  private resetAt = 0;

  /** Records where an answer left the caller's window. */
  note(answer: Answer) {
    const remaining = Number(answer.headers["x-ratelimit-remaining"]);
    const resetSeconds = Number(answer.headers["x-ratelimit-reset"]);
    if (!Number.isFinite(remaining) || !Number.isFinite(resetSeconds)) return;
    this.remaining = remaining;
    this.resetAt = Date.now() + resetSeconds * 1_000;
  }

  /** Waits for the window to roll over when the last answer left no calls. */
  async beforeNextCall() {
    if (this.remaining > 0) return;
    const wait = Math.max(0, this.resetAt - Date.now()) + 1_000;
    test.info().setTimeout(test.info().timeout + wait);
    await new Promise((resolve) => setTimeout(resolve, wait));
    this.remaining = Number.POSITIVE_INFINITY;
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

/**
 * Deletes the signed-in user's schedules of these workflows, and returns what
 * failed. Only theirs: an account the journey reuses (PLAYWRIGHT_JOURNEY_EMAIL)
 * keeps its own schedules, as do journeys running beside this one.
 */
export async function deleteSchedulesOf(page: Page, workflows: Workflow[]) {
  const graphIDs = new Set(workflows.map((workflow) => workflow.graphID));
  if (graphIDs.size === 0) return [];
  const failures: string[] = [];
  const listed = await attempt(failures, "listing schedules", () =>
    page.request.get("/api/proxy/api/schedules"),
  );
  if (!listed) return failures;
  let schedules: { id: string; graph_id: string }[];
  try {
    schedules = (await listed.json()) as typeof schedules;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return [...failures, `reading schedules: ${message.split("\n")[0]}`];
  }
  for (const schedule of schedules) {
    if (!graphIDs.has(schedule.graph_id)) continue;
    await attempt(failures, `deleting schedule ${schedule.id}`, () =>
      page.request.delete(`/api/proxy/api/schedules/${schedule.id}`),
    );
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
  upcoming_tasks: { id: string; next_run_time: string }[];
  schedules_unavailable?: boolean;
}

/** A schedule as the API made it: Home is asked about this one alone. */
export interface MadeSchedule {
  id: string;
  next_run_time: string | null;
}

// Home lists only this many schedules coming up, the soonest first
// (`_MAX_UPCOMING` in backend/api/features/home/activity.py).
const HOME_UPCOMING_LIMIT = 4;

// Home gives the scheduler 5 s, then says its schedules are unavailable
// rather than listing none: no answer about them either way.
const NO_ANSWER = /^Home (couldn't|answered|failed)/;

/**
 * Whether Home's dashboard lists the schedule as coming up: "listed", "not
 * listed", "crowded out" (the account's own sooner schedules fill Home's
 * list, as on an account the journey reuses), or why it gave no answer.
 * Never throws, so it can be polled.
 */
export async function comingUpOnHome(page: Page, schedule: MadeSchedule) {
  try {
    const response = await page.request.get("/api/proxy/api/home", {
      timeout: 15_000,
    });
    if (!response.ok()) return `Home answered ${response.status()}`;
    const home = (await response.json()) as HomeDashboard;
    if (home.schedules_unavailable) return "Home couldn't reach the scheduler";
    const upcoming = home.upcoming_tasks;
    if (upcoming.some((task) => task.id === schedule.id)) return "listed";
    const ours = Date.parse(schedule.next_run_time ?? "");
    const full =
      upcoming.length >= HOME_UPCOMING_LIMIT &&
      upcoming.every((task) => Date.parse(task.next_run_time) <= ours);
    return full ? "crowded out" : "not listed";
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return `Home failed: ${message.split("\n")[0]}`;
  }
}

/** Polls past any read of Home that gave no answer, and returns the first
 * that did. */
export async function homeSays(page: Page, schedule: MadeSchedule) {
  let answer = "";
  await expect
    .poll(async () => (answer = await comingUpOnHome(page, schedule)), {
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

/**
 * Whether each call can claim a client address of its own: only against a
 * backend on this machine. There every journey comes from one address, and
 * a stack without TRUSTED_PROXIES reads the client from X-Forwarded-For
 * (TRUSTED_PROXY_COUNT, 3 by default), as CI's does. A deployed stack's
 * proxies append the real address.
 */
export function spreadsClientAddresses() {
  return isLoopbackHost(backendURL());
}

// v2 lets 5 unauthenticated calls a minute through per client address, a
// revoked key's included; where it can, each call claims its own, as sign-ups
// do (authHeaders). Elsewhere `UnauthenticatedPace` keeps within the limit.
// The two proxy entries after the client match the backend's default
// TRUSTED_PROXY_COUNT of 3, which takes the client from the third entry from
// the right (`_client_by_hop_count` in api/external/v2/global_rate_limit.py).
// Were that to change, every call would share one address again, and the
// pace would slow the revoked-key test down rather than fail it.
function ownClientAddress(): Record<string, string> {
  if (!spreadsClientAddresses()) return {};
  return {
    "X-Forwarded-For": `${randomClientAddress()}, 10.0.0.1, 10.0.0.2`,
  };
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

/** The body as JSON, or the text itself when it isn't JSON. */
export function parseJSON(text: string): unknown {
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
