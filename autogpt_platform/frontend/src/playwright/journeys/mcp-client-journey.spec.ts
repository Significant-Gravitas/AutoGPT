import type { Locator, Page } from "@playwright/test";
import { BuildPage } from "../pages/build.page";
import {
  currentSessionID,
  expectChatSettled,
  FOLLOW_UP_REFUSED_AS_TURN_ENDS,
  startChat,
} from "./copilot-chat";
import { expect, test } from "./fixtures";
import {
  addMCPTool,
  ERAS,
  type Era,
  expectNodeShows,
  FAILURE,
  FAKE_MCP_HOST,
  fakeMCPCalls,
  fakeMCPServer,
  mcpNodeRun,
  type NodeRun,
  oneConnection,
  runInBuilder,
  saveWorkflow,
  sentToServer,
  TOOL_NAMES,
  UNAVAILABLE,
  type WorkflowRun,
} from "./mcp-client";
import addScript from "./model-scripts/mcp-add-approved.json";
import searchScript from "./model-scripts/mcp-search-large-server.json";
import {
  expectEachTurnOnce,
  type ModelScript,
  readJournal,
  requireScriptedModel,
  scriptedRun,
} from "./scripted-model";

const ADD_APPROVED: ModelScript = addScript;
const SEARCH_LARGE_SERVER: ModelScript = searchScript;
// The most any one tool result may carry into Otto's context, from a server
// whose tool list is over 600,000 bytes.
const MOST_RESULT_CHARS = 25_000;
const CATALOG_BYTES = 600_000;
// Five model turns and an approval, each turn a Claude Agent SDK session's
// worth on a CI runner.
const CHAT_TEST_TIMEOUT = 180_000;
const MODEL_TURN_TIMEOUT = 60_000;
// Builder, discovery, save and a run, on a slow runner.
const BUILDER_TEST_TIMEOUT = 120_000;

test.describe("MCP client journey", () => {
  test.beforeAll(requireScriptedModel);

  for (const era of ["modern", "legacy"] as const) {
    test(`in the builder, an MCP server speaking ${ERAS[era].version} lists its tools, and a workflow runs its add tool and shows the answer`, async ({
      page,
      journeyUser: _user,
    }) => {
      test.setTimeout(BUILDER_TEST_TIMEOUT);
      const server = fakeMCPServer(era);
      await new BuildPage(page).open();

      const { listing, node } = await addMCPTool(page, server, "add");
      expect(listing.tools.map((tool) => tool.name)).toEqual(TOOL_NAMES);
      expect(listing.protocol_version, "the era the client found").toBe(
        ERAS[era].version,
      );
      expect(
        await sentToServer(server),
        "listing the tools should take one connection",
      ).toEqual(oneConnection(era, "tools/list"));

      await fillAddArguments(node, 19, 23);
      const graphID = await saveWorkflow(page, `Journey MCP ${era}`);
      expect(
        await mcpToolInputs(page, graphID),
        "the saved step should call add on the server with the numbers",
      ).toEqual([
        {
          server_url: server.url,
          selected_tool: "add",
          tool_arguments: { a: 19, b: 23 },
        },
      ]);

      const run = await runInBuilder(page, graphID);
      const step = mcpNodeRun(run);
      expect([run.status, step.status]).toEqual(["COMPLETED", "COMPLETED"]);
      expect(step.output_data).toEqual({ result: [42] });
      await expectNodeShows(node, {
        status: "COMPLETED",
        pin: "Result",
        data: "42",
      });

      const calls = await fakeMCPCalls(server);
      expect(
        await sentToServer(server),
        "the run should call add once, on a connection of its own",
      ).toEqual([
        ...oneConnection(era, "tools/list"),
        ...oneConnection(era, "tools/call add"),
      ]);
      expect(calls.find((call) => call.tool === "add")?.arguments).toEqual({
        a: 19,
        b: 23,
      });
      expect(calls.every((call) => !call.tls && call.status !== null)).toBe(
        true,
      );
      if (era === "modern") {
        expect(
          calls.every((call) => call.protocol_version === ERAS.modern.version),
          "every request should carry the version it speaks",
        ).toBe(true);
      } else {
        const [toolCall] = calls.filter((call) => call.method === "tools/call");
        expect(
          toolCall.session,
          "the call should run in a session",
        ).toBeTruthy();
        expect(
          calls.filter((call) => call.outcome === "session ended"),
          "both sessions should be ended",
        ).toHaveLength(2);
      }
    });
  }

  test("a tool that answers with an error fails its step with that error", async ({
    page,
    journeyUser: _user,
  }) => {
    test.setTimeout(BUILDER_TEST_TIMEOUT);
    const server = fakeMCPServer("modern");
    await new BuildPage(page).open();
    const { node } = await addMCPTool(page, server, "fail");
    const graphID = await saveWorkflow(page, "Journey MCP tool error");

    const run = await runInBuilder(page, graphID);
    const step = mcpNodeRun(run);
    const error = `MCP tool 'fail' returned an error: ${FAILURE}`;
    expect(step.status).toBe("FAILED");
    expect(step.output_data.error).toEqual([error]);
    await expectNodeShows(node, {
      status: "FAILED",
      pin: "Error",
      data: error,
    });

    expect(
      (await fakeMCPCalls(server))
        .filter((call) => call.method === "tools/call")
        .map((call) => [call.tool, call.outcome]),
      "the step should call the tool once",
    ).toEqual([["fail", "tool error"]]);
  });

  test("a server that stops answering mid-run, with a 503 or a closed connection, ends the run with a readable failure instead of a hang", async ({
    page,
    journeyUser: _user,
  }) => {
    test.setTimeout(BUILDER_TEST_TIMEOUT);
    const era: Era = "legacy";
    const down = fakeMCPServer(era);
    const hangsUp = fakeMCPServer(era);
    await new BuildPage(page).open();
    const unavailable = await addMCPTool(page, down, "unavailable");
    const hangUp = await addMCPTool(page, hangsUp, "hang_up");
    const graphID = await saveWorkflow(page, "Journey MCP server down");

    // Each server answers its handshake, then fails the tool call: the
    // run's steps must end on their own, long before a timeout would.
    const run = await runInBuilder(page, graphID);
    const steps = await stepsByTool(page, graphID, run);
    const errors = {
      unavailable: `MCP tool call failed: HTTP 503 Error: Service Unavailable, Body: ${UNAVAILABLE}`,
      hang_up: "MCP tool call failed: Server disconnected",
    };
    expect(
      Object.fromEntries(
        Object.entries(steps).map(([tool, step]) => [
          tool,
          [step.status, step.output_data.error],
        ]),
      ),
    ).toEqual({
      unavailable: ["FAILED", [errors.unavailable]],
      hang_up: ["FAILED", [errors.hang_up]],
    });
    await expectNodeShows(unavailable.node, {
      status: "FAILED",
      pin: "Error",
      data: errors.unavailable,
    });
    await expectNodeShows(hangUp.node, {
      status: "FAILED",
      pin: "Error",
      data: errors.hang_up,
    });

    // A tool call is never sent twice: a server may act on it before it
    // fails. Each session is still ended.
    for (const [server, tool, outcome] of [
      [down, "unavailable", "unavailable"],
      [hangsUp, "hang_up", "hung up"],
    ] as const) {
      const calls = await fakeMCPCalls(server);
      expect(
        calls
          .filter((call) => call.method === "tools/call")
          .map((call) => [call.tool, call.outcome]),
        `${tool} should be called once`,
      ).toEqual([[tool, outcome]]);
      expect(calls.at(-1)?.outcome, `${tool}'s session should end`).toBe(
        "session ended",
      );
    }
  });
});

test.describe("MCP client journey, in a chat", () => {
  // The approval's message can reach the queue as Otto's turn ends.
  test.use({ expectedResponses: [FOLLOW_UP_REFUSED_AS_TURN_ENDS] });
  test.beforeAll(requireScriptedModel);

  test("in a chat, Otto lists the tools of a person's MCP server, asks before running add, and shows the server's answer once they approve", async ({
    page,
    journeyUser: _user,
  }) => {
    test.setTimeout(CHAT_TEST_TIMEOUT);
    // Otto reaches an MCP server only over https.
    const server = fakeMCPServer("modern", { secure: true });
    const run = scriptedRun("mcp-add-approved");
    const texts = ADD_APPROVED.turns.map((turn) => turn.text ?? "");

    await startChat(
      page,
      `Add 19 and 23 with my MCP server at ${server.url} ${run.marker}`,
    );
    const transcript = page.getByRole("log");
    await expect(
      transcript.getByText(texts[2], { exact: true }),
      "Otto should stop and ask for approval",
    ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
    const review = page.locator('[data-slot="pending-reviews-list"]');
    await expect(review).toContainText(
      `Run MCP tool 'add' on ${FAKE_MCP_HOST} with the shown arguments?`,
    );
    const sessionID = await currentSessionID(page);
    await expectChatSettled(page, sessionID);
    expect(
      await sentToServer(server),
      "nothing should run on the server before the person approves",
    ).toEqual(oneConnection("modern", "tools/list"));

    await review.getByRole("button", { name: "Approve", exact: true }).click();
    await expect(
      transcript.getByText(texts[4], { exact: true }),
      "Otto should carry on once the person approves, and give the answer",
    ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
    await expect(review, "the review should be answered").toBeHidden();
    // The resumed call is a step of its own in the chat, under the turn's
    // collapsed list of steps and named by its server and tool; opening it
    // shows what the tool answered.
    const steps = transcript.getByRole("button", { name: "Ran blocks" });
    await expect(steps).toHaveAttribute("aria-expanded", "false");
    await steps.click();
    const resumed = transcript.getByText(
      new RegExp(`^Resumed "${FAKE_MCP_HOST}: add"$`, "i"),
    );
    await expect(
      resumed,
      "the chat should show the call ran, by its server and tool",
    ).toBeVisible();
    await resumed.click();
    await expect(
      transcript.getByText("42", { exact: true }),
      "the step should show the server's answer",
    ).toBeVisible();
    await expectChatSettled(page, sessionID);

    expect(
      await sentToServer(server),
      "add should run once, after the approval",
    ).toEqual([
      ...oneConnection("modern", "tools/list"),
      ...oneConnection("modern", "tools/call add"),
    ]);
    const calls = await fakeMCPCalls(server);
    expect(
      calls.every((call) => call.tls),
      "Otto should reach the server over https",
    ).toBe(true);
    expect(calls.find((call) => call.tool === "add")?.arguments).toEqual({
      a: 19,
      b: 23,
    });
    expectEachTurnOnce(await readJournal(run.nonce), ADD_APPROVED);
  });

  test("in a chat, Otto finds a tool past the first 100 of a person's MCP server by searching its tools, runs it and names what it answered, with no tool result over 25,000 characters", async ({
    page,
    journeyUser: _user,
  }) => {
    test.setTimeout(CHAT_TEST_TIMEOUT);
    const server = fakeMCPServer("modern", { secure: true, catalog: true });
    const run = scriptedRun("mcp-search-large-server");
    const texts = SEARCH_LARGE_SERVER.turns.map((turn) => turn.text ?? "");

    await startChat(
      page,
      `List my projects with my MCP server at ${server.url} ${run.marker}`,
    );
    const transcript = page.getByRole("log");
    await expect(
      transcript.getByText(texts[3], { exact: true }),
      "Otto should name both projects the server answered",
    ).toBeVisible({ timeout: MODEL_TURN_TIMEOUT });
    await expectChatSettled(page, await currentSessionID(page));

    const calls = await fakeMCPCalls(server);
    expect(
      calls
        .filter((call) => call.method === "tools/call")
        .map((call) => call.tool),
      "only list_projects should run on the server",
    ).toEqual(["list_projects"]);
    expect(
      calls.reduce((sent, call) => sent + call.bytes, 0),
      "the server should have sent its whole tool list",
    ).toBeGreaterThan(CATALOG_BYTES);
    const journal = await readJournal(run.nonce);
    expectEachTurnOnce(journal, SEARCH_LARGE_SERVER);
    expect(
      journal
        .flatMap((entry) => entry.tool_results ?? [])
        .filter((result) => result.chars > MOST_RESULT_CHARS)
        .map((result) => [result.tool, result.chars]),
      "no tool result should carry the server's whole list into the chat",
    ).toEqual([]);
  });
});

async function fillAddArguments(node: Locator, a: number, b: number) {
  const numbers = node.getByPlaceholder("Enter number value...");
  await expect(numbers, "add should ask for a and b").toHaveCount(2);
  await numbers.nth(0).fill(String(a));
  await numbers.nth(1).fill(String(b));
}

interface SavedNode {
  id: string;
  input_default: Record<string, unknown>;
}

async function savedNodes(page: Page, graphID: string) {
  const response = await page.request.get(`/api/proxy/api/graphs/${graphID}`);
  expect(response.ok(), `GET the workflow: ${response.status()}`).toBe(true);
  return ((await response.json()) as { nodes: SavedNode[] }).nodes;
}

/** What each saved MCP Tool step calls, and where. */
async function mcpToolInputs(page: Page, graphID: string) {
  return (await savedNodes(page, graphID)).map(({ input_default: input }) => ({
    server_url: input.server_url,
    selected_tool: input.selected_tool,
    tool_arguments: input.tool_arguments,
  }));
}

/** The run's steps by the tool each calls. */
async function stepsByTool(
  page: Page,
  graphID: string,
  run: WorkflowRun,
): Promise<Record<string, NodeRun>> {
  const tools = new Map(
    (await savedNodes(page, graphID)).map((node) => [
      node.id,
      String(node.input_default.selected_tool),
    ]),
  );
  expect(run.node_executions).toHaveLength(tools.size);
  return Object.fromEntries(
    run.node_executions.map((step) => [tools.get(step.node_id), step]),
  );
}
