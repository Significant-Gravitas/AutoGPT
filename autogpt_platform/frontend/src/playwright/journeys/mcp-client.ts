import { randomBytes } from "crypto";
import type { Locator, Page, Response } from "@playwright/test";
import { BuildPage, createUniqueAgentName } from "../pages/build.page";
import { expect } from "./fixtures";

/**
 * The journeys stack's fake MCP server (scripted_model/README.md, "Fake MCP
 * server"). The platform reaches it on the stack's network by the name its
 * TRUST_ENDPOINTS_FOR_REQUESTS lists, as an operator trusts an MCP server of
 * their own: plain http on 4010, https on 4443. A journey reads what it was
 * sent through the scripted model's port on the host.
 */
const SCRIPTED_MODEL_URL =
  process.env.PLAYWRIGHT_SCRIPTED_MODEL_URL ?? "http://localhost:4010";
const FAKE_MCP_ROOTS = {
  http: "http://scripted-model:4010",
  https: "https://scripted-model:4443",
};
export const FAKE_MCP_HOST = "scripted-model";

export type Era = "modern" | "legacy";

export const ERAS = {
  modern: { version: "2026-07-28", serverName: "Journey MCP 2026-07-28" },
  legacy: { version: "2025-03-26", serverName: "Journey MCP 2025-03-26" },
} as const;

export const TOOL_NAMES = ["add", "fail", "unavailable", "hang_up"];
export const FAILURE = "The fake MCP server refused this call on purpose.";
export const UNAVAILABLE = "The fake MCP server is down for this call.";

// What the platform's client sends to start talking to a server of each
// era, and to finish (a legacy session is ended).
const OPENING: Record<Era, string[]> = {
  modern: ["server/discover"],
  legacy: ["server/discover", "initialize", "notifications/initialized"],
};
const CLOSING: Record<Era, string[]> = { modern: [], legacy: ["DELETE"] };

export interface FakeMCPServer {
  era: Era;
  /** Names this server's calls in the fake's calls list. */
  key: string;
  /** The URL a person gives the platform. */
  url: string;
}

export interface FakeMCPCall {
  era: Era;
  tls: boolean;
  http: string;
  method: string | null;
  tool: string | null;
  arguments: Record<string, unknown> | null;
  session: string | null;
  protocol_version: string | null;
  status: number | null;
  outcome: string;
  /** The size of the fake's answer. */
  bytes: number;
}

/** A server of `era` no other test uses; a `catalog` one lists 275 tools. */
export function fakeMCPServer(
  era: Era,
  {
    secure = false,
    catalog = false,
  }: { secure?: boolean; catalog?: boolean } = {},
): FakeMCPServer {
  const prefix = catalog ? "catalog" : "journey";
  const key = `${prefix}-${randomBytes(6).toString("hex")}`;
  const root = FAKE_MCP_ROOTS[secure ? "https" : "http"];
  return { era, key, url: `${root}/mcp/${era}/${key}` };
}

/** Everything the server was sent, oldest first. */
export async function fakeMCPCalls(server: FakeMCPServer) {
  const response = await fetch(
    `${SCRIPTED_MODEL_URL}/__mcp__/calls?key=${encodeURIComponent(server.key)}`,
    { signal: AbortSignal.timeout(5_000) },
  );
  expect(
    response.ok,
    `GET the fake MCP server's calls: ${response.status}`,
  ).toBe(true);
  return ((await response.json()) as { calls: FakeMCPCall[] }).calls;
}

/** What the server was sent, one entry a request: its JSON-RPC method, with
 *  the tool for a tool call, or the HTTP method when it carried none. */
export async function sentToServer(server: FakeMCPServer) {
  return (await fakeMCPCalls(server)).map((call) =>
    call.tool ? `${call.method} ${call.tool}` : (call.method ?? call.http),
  );
}

/** The requests one connection of the platform's client sends `era`'s server
 *  around `requests`. */
export function oneConnection(era: Era, ...requests: string[]) {
  return [...OPENING[era], ...requests, ...CLOSING[era]];
}

/** The node's title: the server's name and the tool's. */
function nodeTitle(era: Era, tool: string) {
  const words = tool
    .split("_")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1));
  return `${ERAS[era].serverName}: ${words.join(" ")}`;
}

/**
 * Adds an MCP Tool block for `tool` on `server` as a person does: MCP Tool in
 * the block menu opens the connect dialog, the server's tools are listed once
 * it answers, and the one picked becomes a node. Returns what the discovery
 * answered and the node.
 */
export async function addMCPTool(
  page: Page,
  server: FakeMCPServer,
  tool: string,
) {
  const build = new BuildPage(page);
  await build.openBlocksPanel();
  await build.searchBlock("MCP Tool");
  const card = page
    .locator('[data-id^="block-card-"]')
    .filter({ has: page.locator("span", { hasText: /^\s*MCP Tool\s*$/ }) })
    .first();
  await expect(card).toBeVisible({ timeout: 15_000 });
  await card.click();

  const connect = page.getByRole("dialog", { name: "Connect to MCP Server" });
  await expect(connect).toBeVisible();
  await connect.getByLabel("Server URL").fill(server.url);
  const answered = page.waitForResponse(isDiscovery);
  await connect.getByRole("button", { name: "Discover Tools" }).click();
  const discovery = await answered;
  expect(discovery.ok(), `discovering the tools: ${discovery.status()}`).toBe(
    true,
  );
  const listing = (await discovery.json()) as {
    tools: { name: string }[];
    server_name: string | null;
    protocol_version: string | null;
  };

  const picker = page.getByRole("dialog", {
    name: `Select a Tool — ${ERAS[server.era].serverName}`,
  });
  await expect(picker, "the dialog should name the server").toBeVisible();
  await expect(
    picker.getByText(
      `Found ${TOOL_NAMES.length} tools. Select one to add to your workflow.`,
    ),
  ).toBeVisible();
  for (const name of TOOL_NAMES) {
    await expect(
      toolCard(picker, name),
      `the dialog should list ${name}`,
    ).toBeVisible();
  }
  await toolCard(picker, tool).click();
  await picker.getByRole("button", { name: "Add Block", exact: true }).click();
  await expect(picker).toBeHidden();

  const node = build.getNodeLocatorByTitle(nodeTitle(server.era, tool));
  await expect(node, "the picked tool should be on the canvas").toBeVisible({
    timeout: 15_000,
  });
  return { listing, node };
}

/** Saves the workflow under a new name and returns its graph's id. */
export async function saveWorkflow(page: Page, prefix: string) {
  const build = new BuildPage(page);
  await build.saveAgent(createUniqueAgentName(prefix), "MCP client journey");
  await build.waitForSaveComplete();
  await build.waitForSaveButton();
  return build.getSavedGraphRef().graphId;
}

export interface NodeRun {
  node_id: string;
  block_id: string;
  status: string;
  input_data: Record<string, unknown>;
  output_data: Record<string, unknown[]>;
}

export interface WorkflowRun {
  status: string;
  node_executions: NodeRun[];
}

/** Runs the saved workflow from the builder and reads the run once it ends,
 *  within `withinMs` of its start. */
export async function runInBuilder(
  page: Page,
  graphID: string,
  withinMs = 45_000,
) {
  const runID = await new BuildPage(page).startRun();
  let run: WorkflowRun = { status: "UNKNOWN", node_executions: [] };
  await expect
    .poll(
      async () => {
        const response = await page.request.get(
          `/api/proxy/api/graphs/${graphID}/executions/${runID}`,
        );
        if (response.ok()) run = (await response.json()) as WorkflowRun;
        return run.status;
      },
      { message: "the run should end, not hang", timeout: withinMs },
    )
    .toMatch(/^(COMPLETED|FAILED|TERMINATED)$/);
  return run;
}

/** What the node shows a person once its run has ended: its status, and the
 *  pin and data of its output. */
export async function expectNodeShows(
  node: Locator,
  { status, pin, data }: { status: string; pin: string; data: string },
) {
  await expect(
    node.getByText(status, { exact: true }),
    `the node should show it ${status.toLowerCase()}`,
  ).toBeVisible({ timeout: 20_000 });
  const output = node.locator('[data-tutorial-id="node-output"]');
  await expect(output, "the node should show its output").toBeVisible();
  await expect(output.getByText(pin, { exact: true })).toBeVisible();
  await expect(output).toContainText(data);
}

/** The MCP Tool node of `run`, which is the workflow's only one. */
export function mcpNodeRun(run: WorkflowRun) {
  const [only] = run.node_executions;
  expect(run.node_executions, "the run should have run one step").toHaveLength(
    1,
  );
  return only;
}

function toolCard(dialog: Locator, tool: string) {
  return dialog
    .getByRole("button")
    .filter({ has: dialog.page().getByText(tool, { exact: true }) });
}

function isDiscovery(response: Response) {
  return (
    response.request().method() === "POST" &&
    new URL(response.url()).pathname.endsWith("/api/mcp/discover-tools")
  );
}
