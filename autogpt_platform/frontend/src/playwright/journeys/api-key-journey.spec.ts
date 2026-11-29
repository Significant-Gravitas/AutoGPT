import type { APIRequestContext, Browser, Page } from "@playwright/test";
import {
  assertRunOutputValue,
  waitForAgentPageLoad,
} from "../pages/library.page";
import { markChangelogSeen } from "../utils/changelog";
import {
  beyondItsPermissions,
  byTheirIDs,
  expectUntouched,
  routesRead,
  runningIt,
  someoneElsesWork,
} from "./api-key-probes";
import {
  comingUpOnHome,
  createKeyInSettings,
  createReportWorkflow,
  deleteButton,
  deleteEverySchedule,
  expectRefusal,
  ExternalAPI,
  homeSays,
  keyDetailsInSettings,
  labelOf,
  listedTools,
  openAPIKeys,
  openNowAndNext,
  OUTPUT_NAME,
  readRun,
  report,
  revokeKeyInSettings,
  type Run,
  type Scope,
  schedulesInApp,
  startRun,
  toolFailed,
  toolText,
  uniqueStamp,
  waitForRunToEnd,
  type Workflow,
  YEARLY,
} from "./external-api";
import { expect, serveHostedFlags, test as journeyTest } from "./fixtures";
import { watchForUnexpectedErrors } from "./guard";
import { finishOttosGreeting, statusInLibrary } from "./home-recent-work";
import { type JourneyUser, provisionNewJourneyUser } from "./journey-user";
import { JOURNEY_USER_AGENT } from "./user-agent";

// The external API as an integrator uses it: a key made in Settings, then
// called on the real stack. The v2 unit tests check each route on its own;
// this checks that what a key may do, what the app shows of it, and when it
// stops working hold together.

// Lists the user's workflows, runs them and reads the runs: nothing more.
const READER: Scope[] = ["READ_LIBRARY", "RUN_AGENT", "READ_RUN"];
const SCHEDULER: Scope[] = [
  "READ_LIBRARY",
  "RUN_AGENT",
  "READ_SCHEDULE",
  "WRITE_SCHEDULE",
];
// Everything a key can do to workflows, runs and schedules.
const EVERYTHING: Scope[] = [
  "READ_LIBRARY",
  "WRITE_LIBRARY",
  "RUN_AGENT",
  "READ_RUN",
  "WRITE_RUN",
  "SHARE_RUN",
  "READ_SCHEDULE",
  "WRITE_SCHEDULE",
  "READ_GRAPH",
  "WRITE_GRAPH",
  "READ_INTEGRATIONS",
];

interface Person {
  page: Page;
  user: JourneyUser;
}

const test = journeyTest.extend<{
  integrator: APIRequestContext;
  someoneElse: Person;
  noScheduleLeft: void;
}>({
  // The integrator's HTTP client: no cookies, so only the key can let it in.
  integrator: async ({ playwright }, provide) => {
    const request = await playwright.request.newContext({
      storageState: { cookies: [], origins: [] },
    });
    await provide(request);
    await request.dispose();
  },
  // Another user, in a browser of their own, whose work no key of the
  // journey user's may reach.
  someoneElse: async ({ browser, baseURL, flagOverrides }, provide) => {
    await asSomeoneElse(browser, { baseURL, flagOverrides }, provide);
  },
  // A schedule left behind fires on a long-lived stack: the journey user's
  // are deleted even when the test stops before it deletes them itself.
  noScheduleLeft: async ({ page }, provide) => {
    await provide();
    expect(
      await deleteEverySchedule(page),
      "teardown should delete every schedule",
    ).toEqual([]);
  },
});

test.describe("API key journey", () => {
  test("a key made in Settings with three permissions lists, runs and reads the user's workflow, the app shows its run, and every other route refuses it in the API's error shape", async ({
    page,
    journeyUser: _user,
    integrator,
  }) => {
    const workflow = await createReportWorkflow(page, "Journey API key");
    const key = await createKeyInSettings(page, "Journey reader", READER);
    const api = new ExternalAPI(integrator, key);

    const listed = await api.list<{ id: string; graph_id: string }>(
      "/library/agents",
    );
    expect(
      listed.find((agent) => agent.graph_id === workflow.graphID),
      "the key should list the user's workflow",
    ).toMatchObject({ id: workflow.libraryAgentID, name: workflow.name });

    const topic = `topic ${uniqueStamp()}`;
    const started = await startRun(api, workflow, topic);
    const run = await waitForRunToEnd(api, started.id);
    expect(run, "the run should complete with the report").toMatchObject({
      graph_id: workflow.graphID,
      status: "COMPLETED",
      inputs: { topic },
      outputs: { [OUTPUT_NAME]: [report(topic)] },
    });
    const runs = await api.list<Run>("/runs", { graph_id: workflow.graphID });
    expect(runs.map((listedRun) => listedRun.id)).toEqual([run.id]);

    for (const attempt of beyondItsPermissions(workflow, run.id)) {
      await expectRefusal(
        await attempt.send(api),
        { status: 403, code: "forbidden", says: attempt.lacks },
        `${attempt.what} without ${attempt.lacks}`,
      );
    }
    // Refused, so nothing happened.
    const after = await readRun(api, run.id);
    expect(after.status, "the run should be neither stopped nor deleted").toBe(
      "COMPLETED",
    );
    expect(
      await schedulesInApp(page, workflow),
      "no schedule should have been made",
    ).toEqual([]);
    const agent = await api.get(`/library/agents/${workflow.libraryAgentID}`);
    expect(
      ((await agent.json()) as { is_favorite: boolean }).is_favorite,
      "the workflow should not have been changed",
    ).toBe(false);

    // The run the key started is in the workflow's Library page, as the API
    // reported it.
    await page.goto(
      `/library/agents/${workflow.libraryAgentID}?activeTab=runs&activeItem=${run.id}`,
    );
    await waitForAgentPageLoad(page);
    expect(
      await statusInLibrary(page, run.id),
      "the Library should show the run completed",
    ).toBe("completed");
    await assertRunOutputValue(page, OUTPUT_NAME, report(topic));

    expect(
      await keyDetailsInSettings(page, key),
      "Settings should show the key's permissions, and that it has been used",
    ).toEqual({ scopes: READER.map(labelOf).sort(), used: true });
  });

  test("a schedule made through the API shows in the workflow's Library page and on Home, and deleting it through the API takes it off both", async ({
    page,
    journeyUser: _user,
    integrator,
    noScheduleLeft: _cleanup,
  }) => {
    // Until the user has chatted once, Home shows Otto's greeting instead.
    await finishOttosGreeting(page);
    const workflow = await createReportWorkflow(page, "Journey API schedule");
    const key = await createKeyInSettings(page, "Journey scheduler", SCHEDULER);
    const api = new ExternalAPI(integrator, key);

    const name = `Journey schedule ${uniqueStamp()}`;
    const topic = `topic ${uniqueStamp()}`;
    const created = await api.post("/schedules", {
      graph_id: workflow.graphID,
      name,
      cron: YEARLY,
      inputs: { topic },
      timezone: "UTC",
    });
    expect(
      created.status(),
      `creating the schedule: ${await created.text()}`,
    ).toBe(201);
    const schedule = (await created.json()) as {
      id: string;
      next_run_time: string | null;
    };
    expect(schedule).toMatchObject({
      name,
      graph_id: workflow.graphID,
      graph_version: workflow.version,
      cron: YEARLY,
      timezone: "UTC",
      inputs: { topic },
    });
    expect(schedule.next_run_time, "it should have a next run").toBeTruthy();
    expect(
      (await api.list("/schedules")).map((listed) => listed.id),
      "the key should list it",
    ).toEqual([schedule.id]);
    expect(
      (await schedulesInApp(page, workflow)).map((listed) => listed.id),
      "the app should read the same schedule",
    ).toEqual([schedule.id]);

    const listing = await openInLibrary(page, workflow);
    await expect(
      listing.scheduledTab,
      "the workflow's Library page should count the schedule",
    ).toHaveAccessibleName(/^Scheduled\s*1$/);
    await listing.scheduledTab.click();
    // The tab opens the schedule beside the list too, so look in the list.
    await expect(
      page
        .getByRole("tabpanel", { name: /^Scheduled/ })
        .getByText(name, { exact: true }),
      "the workflow's Library page should list the schedule",
    ).toBeVisible();
    await expect
      .poll(() => comingUpOnHome(page, schedule.id), {
        message: "Home's dashboard should list the schedule as coming up",
        timeout: 30_000,
      })
      .toBe("listed");
    const comingUp = await openNowAndNext(page);
    await expect(
      comingUp.getByText(name, { exact: true }),
      "Home should show the schedule coming up",
    ).toBeVisible();

    const deleted = await api.delete(`/schedules/${schedule.id}`);
    expect(
      deleted.status(),
      `deleting the schedule: ${await deleted.text()}`,
    ).toBe(204);
    expect(
      await api.list("/schedules"),
      "the key should no longer list it",
    ).toEqual([]);
    expect(
      await schedulesInApp(page, workflow),
      "the app should no longer read it",
    ).toEqual([]);

    // With no run and no schedule left, the page shows its empty view, which
    // it does only once it has read the workflow's schedules.
    const emptied = await openInLibrary(page, workflow);
    await expect(
      emptied.emptyView,
      "the Library page should show nothing scheduled",
    ).toBeVisible();
    await expect(page.getByText(name, { exact: true })).toHaveCount(0);
    // Home reads the scheduler on every visit: its first answer should drop it.
    expect(
      await homeSays(page, schedule.id),
      "Home's dashboard should drop the deleted schedule",
    ).toBe("not listed");
    const afterwards = await openNowAndNext(page);
    await expect(
      afterwards.getByText("Nothing is scheduled", { exact: true }),
      "Home should show nothing coming up",
    ).toBeVisible();
    await expect(afterwards.getByText(name, { exact: true })).toHaveCount(0);
  });

  test("revoking a key in Settings refuses its very next call on every route it used, while the user's other key keeps working", async ({
    page,
    journeyUser: _user,
    integrator,
  }) => {
    const workflow = await createReportWorkflow(page, "Journey revoked key");
    const revoked = await createKeyInSettings(page, "Journey revoked", READER);
    const kept = await createKeyInSettings(page, "Journey kept", READER);
    const before = new ExternalAPI(integrator, revoked);

    const run = await waitForRunToEnd(
      before,
      (await startRun(before, workflow, `topic ${uniqueStamp()}`)).id,
    );
    expect(run.status).toBe("COMPLETED");
    const reads = routesRead(workflow, run.id);
    for (const call of reads) {
      expect(
        await call.send(before),
        `${call.what} should work before the key is revoked`,
      ).toBe(200);
    }

    await revokeKeyInSettings(page, revoked);
    // At once, with no grace period: each route's next call is refused, the
    // run it started first included.
    for (const call of [runningIt(workflow), ...reads]) {
      expect(
        await call.send(before),
        `${call.what} should be refused once the key is revoked`,
      ).toBe(401);
    }
    await expectRefusal(
      await before.get("/library/agents"),
      { status: 401, code: "unauthorized", says: "Invalid API key" },
      "a revoked key",
    );
    await expect(
      deleteButton(page, revoked.name),
      "Settings should drop the revoked key",
    ).toHaveCount(0);

    const other = new ExternalAPI(integrator, kept);
    expect(
      (await other.list<{ id: string }>("/library/agents")).map(
        (agent) => agent.id,
      ),
      "the other key should still list the workflow",
    ).toContain(workflow.libraryAgentID);
    expect(
      (await other.list<Run>("/runs", { graph_id: workflow.graphID })).map(
        (listed) => listed.id,
      ),
      "the revoked key's refused run should have started nothing",
    ).toEqual([run.id]);
    expect((await readRun(other, run.id)).status).toBe("COMPLETED");
    await openAPIKeys(page);
    await expect(deleteButton(page, kept.name)).toBeVisible();
  });

  test("a key never reaches another user's workflow, run or schedule, by id or in a list", async ({
    page,
    journeyUser: _user,
    integrator,
    someoneElse,
  }) => {
    const theirs = await someoneElsesWork(someoneElse.page);
    const own = await createReportWorkflow(page, "Journey own workflow");
    const key = await createKeyInSettings(
      page,
      "Journey neighbour",
      EVERYTHING,
    );
    const api = new ExternalAPI(integrator, key);

    const answers: string[] = [];
    for (const probe of byTheirIDs(theirs)) {
      const response = await probe.send(api);
      answers.push(await response.text());
      await expectRefusal(
        response,
        { status: 404, code: "not_found", says: "not found" },
        probe.what,
      );
    }

    const lists = {
      workflows: await api.list("/library/agents"),
      graphs: await api.list("/graphs"),
      runs: await api.list("/runs"),
      schedules: await api.list("/schedules"),
      "runs of their workflow": await api.list("/runs", {
        graph_id: theirs.workflow.graphID,
      }),
      "schedules of their workflow": await api.list("/schedules", {
        graph_id: theirs.workflow.graphID,
      }),
    };
    const listedIDs = Object.values(lists).flatMap((items) =>
      items.map((item) => item.id),
    );
    for (const id of [
      theirs.workflow.libraryAgentID,
      theirs.workflow.graphID,
      theirs.runID,
      theirs.scheduleID,
    ]) {
      expect(listedIDs, "no list should hold anything of theirs").not.toContain(
        id,
      );
    }
    expect(
      lists.workflows.map((item) => item.id),
      "the key should list the user's own workflow",
    ).toContain(own.libraryAgentID);

    const viewed = await api.mcp("tools/call", {
      name: "view_agent_output",
      arguments: {
        library_agent_id: theirs.workflow.libraryAgentID,
        execution_id: theirs.runID,
      },
    });
    expect(viewed.status).toBe(200);
    // The tool answers a workflow it can't reach as no results, not an error.
    expect(
      toolText(viewed.reply),
      "MCP should not find their workflow",
    ).toContain(
      `Library workflow '${theirs.workflow.libraryAgentID}' not found`,
    );
    answers.push(toolText(viewed.reply), JSON.stringify(lists));
    for (const answer of answers) {
      expect(answer, "no answer should carry their run's report").not.toContain(
        theirs.topic,
      );
      expect(answer, "no answer should name their workflow").not.toContain(
        theirs.workflow.name,
      );
    }

    await expectUntouched(someoneElse.page, theirs);
  });

  test("an MCP client with the key lists only the tools its permissions cover, reads the run with one, and is refused the others as REST refuses them", async ({
    page,
    journeyUser: _user,
    integrator,
  }) => {
    const workflow = await createReportWorkflow(page, "Journey MCP");
    const key = await createKeyInSettings(page, "Journey MCP client", READER);
    const api = new ExternalAPI(integrator, key);
    const topic = `topic ${uniqueStamp()}`;
    const run = await waitForRunToEnd(
      api,
      (await startRun(api, workflow, topic)).id,
    );
    expect(run.status).toBe("COMPLETED");

    const listing = await api.mcp("tools/list");
    expect(listing.status, "listing the tools").toBe(200);
    const tools = listedTools(listing.reply);
    expect(
      tools.find((tool) => tool.name === "view_agent_output")?._meta
        ?.required_scopes,
      "each tool should say what it needs",
    ).toEqual(["READ_RUN"]);
    for (const tool of tools) {
      expect(
        (tool._meta?.required_scopes ?? []).filter(
          (scope) => !READER.includes(scope as Scope),
        ),
        `${tool.name} should be listed only if the key covers it`,
      ).toEqual([]);
    }
    const names = tools.map((tool) => tool.name);
    expect(names).toEqual(
      expect.arrayContaining([
        "find_library_agent",
        "run_agent",
        "view_agent_output",
      ]),
    );
    for (const hidden of [
      "get_platform_info",
      "list_schedules",
      "web_fetch",
      "web_search",
      "create_agent",
    ]) {
      expect(names, `${hidden} needs more than the key has`).not.toContain(
        hidden,
      );
    }

    const read = await api.mcp("tools/call", {
      name: "view_agent_output",
      arguments: {
        library_agent_id: workflow.libraryAgentID,
        execution_id: run.id,
      },
    });
    expect(read.status).toBe(200);
    expect(toolFailed(read.reply), toolText(read.reply)).toBe(false);
    expect(
      toolText(read.reply),
      "the tool should return the run's report, as REST did",
    ).toContain(report(topic));

    // The same data REST refuses without the permission, MCP refuses too.
    for (const pair of [
      {
        tool: "get_platform_info",
        args: { topic: "subscription" },
        rest: "/credits/subscription",
        lacks: "READ_CREDITS",
      },
      {
        tool: "list_schedules",
        args: {},
        rest: "/schedules",
        lacks: "READ_SCHEDULE",
      },
    ]) {
      const called = await api.mcp("tools/call", {
        name: pair.tool,
        arguments: pair.args,
      });
      expect(toolFailed(called.reply), `${pair.tool} should be refused`).toBe(
        true,
      );
      expect(toolText(called.reply)).toContain(
        `Missing required permission(s): ${pair.lacks}`,
      );
      await expectRefusal(
        await api.get(pair.rest),
        { status: 403, code: "forbidden", says: pair.lacks },
        `GET ${pair.rest}`,
      );
    }
    // A tool that spends the platform's resources needs USE_TOOLS.
    const fetched = await api.mcp("tools/call", {
      name: "web_fetch",
      arguments: { url: "https://example.com/" },
    });
    expect(toolFailed(fetched.reply), "web_fetch should be refused").toBe(true);
    expect(toolText(fetched.reply)).toContain(
      "Missing required permission(s): USE_TOOLS",
    );
  });
});

// The workflow's Library page, read fresh: its Scheduled tab, or the empty
// view it shows once it has read that the workflow has no runs or schedules.
async function openInLibrary(page: Page, workflow: Workflow) {
  await page.goto(`/library/agents/${workflow.libraryAgentID}`);
  await waitForAgentPageLoad(page);
  const scheduledTab = page.getByRole("tab", { name: /^Scheduled/ });
  const emptyView = page.getByRole("button", {
    name: "Setup your task",
    exact: true,
  });
  await expect(scheduledTab.or(emptyView)).toBeVisible();
  return { scheduledTab, emptyView };
}

// A brand-new user, signed in, in a browser context of their own that gets
// what the journey's context gets: its user agent and flags, the changelog
// marked seen, and the guard, whose findings fail the journey.
async function asSomeoneElse(
  browser: Browser,
  {
    baseURL,
    flagOverrides,
  }: { baseURL: string | undefined; flagOverrides: Record<string, unknown> },
  body: (person: Person) => Promise<void>,
) {
  const context = await browser.newContext({
    baseURL,
    bypassCSP: true,
    userAgent: JOURNEY_USER_AGENT,
  });
  const guard = watchForUnexpectedErrors(context, []);
  try {
    await markChangelogSeen(context);
    await serveHostedFlags(context, flagOverrides);
    const page = await context.newPage();
    const user = await provisionNewJourneyUser(page);
    try {
      await body({ page, user });
    } finally {
      // Soft: a failed cleanup mustn't hide why the test failed.
      expect
        .soft(
          await deleteEverySchedule(page),
          "teardown should delete the other user's schedules",
        )
        .toEqual([]);
    }
    const problems = await guard.collect();
    expect(
      problems,
      `the other user hit ${problems.length} unexpected error(s):\n\n` +
        problems.join("\n\n"),
    ).toEqual([]);
  } finally {
    await context.close();
  }
}
