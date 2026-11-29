import type { APIRequestContext, Page } from "@playwright/test";
import {
  assertRunOutputValue,
  waitForAgentPageLoad,
} from "../pages/library.page";
import {
  beyondItsPermissions,
  byTheirIDs,
  expectRefusedAsRevoked,
  expectUntouched,
  routesRead,
  runningIt,
  someoneElsesWork,
} from "./api-key-probes";
import {
  type APIKey,
  comingUpOnHome,
  createKeyInSettings,
  createReportWorkflow,
  deleteButton,
  deleteSchedulesOf,
  expectRefusal,
  ExternalAPI,
  farOffCron,
  homeSays,
  keyDetailsInSettings,
  labelOf,
  listedTools,
  type MadeKey,
  openAPIKeys,
  openNowAndNext,
  OUTPUT_NAME,
  readRun,
  report,
  revokeKeys,
  revokeKeyInSettings,
  revokeLeftoverKeys,
  type Run,
  type Scope,
  schedulesInApp,
  startRun,
  toolFailed,
  toolText,
  UnauthenticatedPace,
  uniqueStamp,
  waitForRunToEnd,
  type Workflow,
} from "./external-api";
import {
  asAnotherPerson,
  expect,
  type Person,
  test as journeyTest,
} from "./fixtures";
import { finishOttosGreeting, statusInLibrary } from "./home-recent-work";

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

interface OtherUser extends Person {
  /** Their workflows, whose schedules their teardown deletes. */
  workflows: Workflow[];
}

const test = journeyTest.extend<{
  integrator: APIRequestContext;
  newKey: (prefix: string, scopes: Scope[]) => Promise<APIKey>;
  ownSchedules: Workflow[];
  someoneElse: OtherUser;
}>({
  // The integrator's HTTP client: no cookies, so only the key can let it in.
  integrator: async ({ playwright }, provide) => {
    const request = await playwright.request.newContext({
      storageState: { cookies: [], origins: [] },
    });
    await provide(request);
    await request.dispose();
  },
  // Makes a key in Settings. Every key a test makes is revoked at teardown,
  // so none stays live on an account the journey reuses; on such an account
  // the keys an earlier run left live are revoked first.
  newKey: async ({ page, journeyUser: _user }, provide) => {
    expect
      .soft(
        await revokeLeftoverKeys(page),
        "the keys an earlier run left should be revoked",
      )
      .toEqual([]);
    const made: MadeKey[] = [];
    await provide((prefix, scopes) =>
      createKeyInSettings(page, prefix, scopes, made),
    );
    // Soft, as every teardown check here: it mustn't hide why a test failed.
    expect
      .soft(
        await revokeKeys(page, made),
        "teardown should revoke every key the test made",
      )
      .toEqual([]);
  },
  // The journey user's workflows. Their schedules are deleted at teardown,
  // even when the test stops first, as one left behind fires on a long-lived
  // stack; only theirs, so a reused account keeps its own.
  ownSchedules: async ({ page }, provide) => {
    const workflows: Workflow[] = [];
    await provide(workflows);
    expect
      .soft(
        await deleteSchedulesOf(page, workflows),
        "teardown should delete the test's schedules",
      )
      .toEqual([]);
  },
  // Another user, in a browser of their own, whose work no key of the
  // journey user's may reach.
  someoneElse: async ({ browser, baseURL, flagOverrides }, provide) => {
    await asAnotherPerson(
      browser,
      { baseURL, flagOverrides, who: "the other user" },
      async (person) => {
        const workflows: Workflow[] = [];
        try {
          await provide({ ...person, workflows });
        } finally {
          expect
            .soft(
              await deleteSchedulesOf(person.page, workflows),
              "teardown should delete the other user's schedules",
            )
            .toEqual([]);
        }
      },
    );
  },
});

test.describe("API key journey", () => {
  test("a key made in Settings with three permissions lists, runs and reads the user's workflow, the app shows its run, and every other route refuses it in the API's error shape", async ({
    page,
    journeyUser: _user,
    integrator,
    newKey,
    ownSchedules,
  }) => {
    const workflow = await createReportWorkflow(page, "Journey API key");
    // A schedule the key was wrongly let make would be the test's to delete.
    ownSchedules.push(workflow);
    const key = await newKey("Journey reader", READER);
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
    expect(after.is_shared, "the run should not have been shared").toBe(false);
    expect(
      await schedulesInApp(page, workflow),
      "no schedule should have been made",
    ).toEqual([]);
    const agent = await api.get(`/library/agents/${workflow.libraryAgentID}`);
    expect(agent.status(), `reading the workflow: ${await agent.text()}`).toBe(
      200,
    );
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
    newKey,
    ownSchedules,
  }) => {
    // Its waits on Home alone can take 3 minutes (two 30 s polls, two loads
    // allowed 60 s each), and its Settings and Library pages one more: the
    // named wait that stalls should fail, not the test's own timeout.
    test.setTimeout(270_000);
    // Until the user has chatted once, Home shows Otto's greeting instead.
    await finishOttosGreeting(page);
    const workflow = await createReportWorkflow(page, "Journey API schedule");
    ownSchedules.push(workflow);
    const key = await newKey("Journey scheduler", SCHEDULER);
    const api = new ExternalAPI(integrator, key);

    const name = `Journey schedule ${uniqueStamp()}`;
    const cron = farOffCron();
    const topic = `topic ${uniqueStamp()}`;
    const created = await api.post("/schedules", {
      graph_id: workflow.graphID,
      name,
      cron,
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
      cron,
      timezone: "UTC",
      inputs: { topic },
    });
    expect(schedule.next_run_time, "it should have a next run").toBeTruthy();
    // Only this workflow's: an account the journey reuses has its own.
    const ofTheWorkflow = { graph_id: workflow.graphID };
    expect(
      (await api.list("/schedules", ofTheWorkflow)).map((listed) => listed.id),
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
    // Home lists the soonest few schedules, so a reused account's own can
    // crowd this one out, half a year away; there is nothing to check then.
    let onHome = "";
    await expect
      .poll(async () => (onHome = await comingUpOnHome(page, schedule)), {
        message: "Home's dashboard should list the schedule as coming up",
        timeout: 30_000,
      })
      .toMatch(/^(listed|crowded out)$/);
    if (onHome === "listed") {
      const comingUp = await openNowAndNext(page);
      await expect(
        comingUp.getByText(name, { exact: true }),
        "Home should show the schedule coming up",
      ).toBeVisible();
    } else {
      test.info().annotations.push({
        type: "unchecked",
        description:
          "Home's Now & next: the account's own sooner schedules fill its list",
      });
    }

    const deleted = await api.delete(`/schedules/${schedule.id}`);
    expect(
      deleted.status(),
      `deleting the schedule: ${await deleted.text()}`,
    ).toBe(204);
    expect(
      await api.list("/schedules", ofTheWorkflow),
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
    if (onHome !== "listed") return;
    // Home reads the scheduler on every visit: its first answer should drop
    // it. Other schedules of a reused account may stay.
    expect(
      await homeSays(page, schedule),
      "Home's dashboard should drop the deleted schedule",
    ).not.toBe("listed");
    const afterwards = await openNowAndNext(page);
    await expect(
      afterwards.getByText("Coming up", { exact: true }),
      "Home should show what is coming up",
    ).toBeVisible();
    await expect(
      afterwards.getByText(name, { exact: true }),
      "Home should no longer show the deleted schedule",
    ).toHaveCount(0);
  });

  test("revoking a key in Settings refuses its very next call on every route it used, while the user's other key keeps working", async ({
    page,
    journeyUser: _user,
    integrator,
    newKey,
  }) => {
    const workflow = await createReportWorkflow(page, "Journey revoked key");
    const revoked = await newKey("Journey revoked", READER);
    const kept = await newKey("Journey kept", READER);
    const before = new ExternalAPI(integrator, revoked);

    const run = await waitForRunToEnd(
      before,
      (await startRun(before, workflow, `topic ${uniqueStamp()}`)).id,
    );
    expect(run.status).toBe("COMPLETED");
    const reads = routesRead(workflow, run.id);
    for (const call of reads) {
      expect(
        (await call.send(before)).status,
        `${call.what} should work before the key is revoked`,
      ).toBe(200);
    }

    await revokeKeyInSettings(page, revoked);
    // Each route's next call is refused, starting with a run. The first goes
    // at once, as revoking has no grace period; the rest keep within the
    // limit the API sets on unauthenticated calls, as a revoked key's are.
    const pace = new UnauthenticatedPace();
    for (const [index, call] of [runningIt(workflow), ...reads].entries()) {
      if (index > 0) await pace.beforeNextCall();
      const answer = await call.send(before);
      pace.note(answer);
      expectRefusedAsRevoked(call, answer);
    }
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
    newKey,
    ownSchedules,
    someoneElse,
  }) => {
    // Their run gets 60 s to complete, after signing a second user up, and
    // the probes follow a key made in Settings: more than the default 90 s.
    test.setTimeout(180_000);
    const theirs = await someoneElsesWork(
      someoneElse.page,
      someoneElse.workflows,
    );
    const own = await createReportWorkflow(page, "Journey own workflow");
    // A schedule a probe was wrongly let make on their workflow would be on
    // the journey user's account, the test's to delete.
    ownSchedules.push(own, theirs.workflow);
    const key = await newKey("Journey neighbour", EVERYTHING);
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
    // A tool that writes as well: run_agent, which would start a run.
    const ran = await api.mcp("tools/call", {
      name: "run_agent",
      arguments: {
        library_agent_id: theirs.workflow.libraryAgentID,
        inputs: { topic: "a probe" },
      },
    });
    expect(ran.status).toBe(200);
    expect(toolText(ran.reply), "MCP should not run their workflow").toContain(
      `Library workflow '${theirs.workflow.libraryAgentID}' not found`,
    );
    expect(
      await api.list("/runs", { graph_id: theirs.workflow.graphID }),
      "no run of their workflow should have started for the key",
    ).toEqual([]);
    answers.push(
      toolText(viewed.reply),
      toolText(ran.reply),
      JSON.stringify(lists),
    );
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
    newKey,
  }) => {
    const workflow = await createReportWorkflow(page, "Journey MCP");
    const key = await newKey("Journey MCP client", READER);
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
      // Required: a tool that didn't say would pass for one needing nothing.
      const needs = tool._meta?.required_scopes;
      expect(
        Array.isArray(needs),
        `${tool.name} should say what it needs`,
      ).toBe(true);
      expect(
        (needs ?? []).filter((scope) => !READER.includes(scope as Scope)),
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
