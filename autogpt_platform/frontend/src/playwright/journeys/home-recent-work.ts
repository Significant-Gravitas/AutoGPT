import {
  errors,
  expect,
  type Locator,
  type Page,
  type Response,
} from "@playwright/test";
import { createUniqueAgentName } from "../pages/build.page";
import { waitForAgentPageLoad } from "../pages/library.page";
import { type Agent, openRunDialog } from "./typed-inputs";

// The Home "Recent work" journey's steps: a workflow saved with the request
// the builder's Save sends, run and scheduled from its Library page the way a
// person does, then read off Home's Recent work card.

/** A one-step workflow's step: a block and the inputs it is saved with. */
interface Step {
  blockID: string;
  inputs: Record<string, unknown>;
}

// Store Value: a step that always succeeds.
const STORE_VALUE: Step = {
  blockID: "1ff065e9-88e8-4358-9d82-8dc91f622ba9",
  inputs: { input: "done" },
};

/** Get List Item past the end of a one-item list: a step that always fails.
 * A failed step doesn't fail its run, which completes with errors. */
export const FAILING_STEP: Step = {
  blockID: "262ca24c-1025-43cf-a578-534e23234e97",
  inputs: { list: ["only"], index: 5 },
};

// Longer than Home's own 5 s wait on the scheduler
// (`schedule_read_timeout_seconds`), so a slow answer still counts as one.
const HOME_READ_TIMEOUT_MS = 15_000;
// A read still in flight: nothing it found counts until it answers.
const NO_ANSWER = "got no answer";

/** What Home calls a workflow it can't name (DEFAULT_AGENT_NAME in
 * backend/copilot/briefing/outcome.py). */
export const UNNAMED_WORKFLOW = "Workflow task";

export interface Workflow extends Agent {
  name: string;
}

export interface Schedule {
  id: string;
  name: string;
}

interface HomeDashboard {
  recent_work?: {
    groups?: { items?: { category: string; title: string }[] }[];
  } | null;
}

/** Saves a one-step workflow with no inputs, Store Value unless given another
 * step, as the builder does. */
export async function createWorkflow(
  page: Page,
  prefix: string,
  step: Step = STORE_VALUE,
): Promise<Workflow> {
  const name = createUniqueAgentName(prefix);
  const response = await page.request.post("/api/proxy/api/internal/graphs", {
    data: {
      source: "builder",
      graph: {
        name,
        description: "One step, for the Home recent work journey",
        is_active: true,
        nodes: [
          {
            id: "step",
            block_id: step.blockID,
            input_default: step.inputs,
            metadata: { position: { x: 0, y: 0 } },
            input_links: [],
            output_links: [],
          },
        ],
        links: [],
      },
    },
  });
  expect(response.ok(), `saving ${name}: ${response.status()}`).toBe(true);
  const { id: graphID } = (await response.json()) as { id: string };
  const entry = await page.request.get(
    `/api/proxy/api/internal/library/agents/by-graph/${graphID}`,
  );
  expect(entry.ok(), `reading ${name}'s Library entry: ${entry.status()}`).toBe(
    true,
  );
  return {
    name,
    graphID,
    libraryAgentID: ((await entry.json()) as { id: string }).id,
  };
}

/** Schedules the workflow from its Library page's run dialog, keeping the
 * dialog's own timing (weekly, Monday 09:00). */
export async function scheduleInLibrary(
  page: Page,
  workflow: Workflow,
  name: string,
): Promise<Schedule> {
  const runDialog = await openRunDialog(page, workflow);
  await runDialog.getByRole("button", { name: "Schedule Task" }).click();
  const dialog = page.getByRole("dialog", { name: "Schedule Run" });
  await dialog.getByLabel("Schedule Name").fill(name);
  // Saving waits on the scheduler service, which is slow on a cold stack.
  const [response] = await Promise.all([
    page.waitForResponse(isScheduleCreate(workflow), { timeout: 30_000 }),
    dialog.getByRole("button", { name: "Schedule", exact: true }).click(),
  ]);
  expect(
    response.ok(),
    `scheduling ${workflow.name}: ${response.status()}`,
  ).toBe(true);
  await expect(dialog).toBeHidden({ timeout: 30_000 });
  return { id: ((await response.json()) as { id: string }).id, name };
}

/** Deletes the schedule from the workflow's Library page. */
export async function deleteScheduleInLibrary(
  page: Page,
  workflow: Workflow,
  schedule: Schedule,
) {
  await page.goto(workflowLink(workflow));
  await waitForAgentPageLoad(page);
  await page.getByRole("tab", { name: /^Scheduled/ }).click();
  await page.getByText(schedule.name, { exact: true }).first().click();
  await expect(page.getByText("Next run", { exact: true })).toBeVisible();
  await page
    .getByRole("button", { name: "Delete schedule", exact: true })
    .first()
    .click();
  await page
    .getByRole("dialog", { name: "Delete schedule", exact: true })
    .getByRole("button", { name: "Delete Schedule", exact: true })
    .click();
  await expect
    .poll(() => listSchedules(page, workflow), {
      message: "the Library should delete the schedule",
    })
    .toEqual([]);
}

export async function listSchedules(page: Page, workflow: Workflow) {
  const response = await page.request.get(
    `/api/proxy/api/internal/graphs/${workflow.graphID}/schedules`,
  );
  expect(response.ok(), `listing schedules: ${response.status()}`).toBe(true);
  return (await response.json()) as Schedule[];
}

export async function deleteSchedule(page: Page, scheduleID: string) {
  const response = await page.request.delete(
    `/api/proxy/api/internal/schedules/${scheduleID}`,
  );
  expect(
    response.ok(),
    `deleting schedule ${scheduleID}: ${response.status()}`,
  ).toBe(true);
}

/** Deletes every schedule each workflow has. Tries them all, and returns
 * what failed rather than stopping at the first failure. */
export async function deleteEverySchedule(page: Page, workflows: Workflow[]) {
  const failures: string[] = [];
  for (const workflow of workflows) {
    const schedules = await attempt(failures, () =>
      listSchedules(page, workflow),
    );
    for (const schedule of schedules ?? []) {
      await attempt(failures, () => deleteSchedule(page, schedule.id));
    }
  }
  return failures;
}

/** Retires Otto's first greeting, as sending the first message does. Until
 * then Home shows the greeting in place of its cards, so a user who has never
 * chatted sees no Recent work card. */
export async function finishOttosGreeting(page: Page) {
  const response = await page.request.post(
    "/api/proxy/api/internal/onboarding/brain-dump/intro/complete",
  );
  expect(response.ok(), `finishing Otto's greeting: ${response.status()}`).toBe(
    true,
  );
}

/** Opens Home and returns its Recent work card. The card draws only once the
 * dashboard has loaded, so what it shows comes from this visit's read. */
export async function openHome(page: Page) {
  const [dashboard] = await Promise.all([
    page.waitForResponse(isHomeRead, { timeout: 30_000 }),
    page.goto("/home"),
  ]);
  expect(dashboard.status(), "reading Home's dashboard").toBe(200);
  const card = page.getByRole("region", { name: "Recent work", exact: true });
  await expect(card, "Home should show its Recent work card").toBeVisible();
  return card;
}

/** Waits for Home's dashboard to list the schedule: the scheduler records a
 * new schedule's activity in the background, a moment after it answers. */
export async function waitForHomeToList(page: Page, schedule: Schedule) {
  await expect
    .poll(() => homeListing(page, schedule), {
      message: `Home's dashboard should list the schedule "${schedule.name}"`,
      timeout: 30_000,
      intervals: [1_000],
    })
    .toBe("listed");
}

/** Waits up to 10 s for Home's dashboard to stop listing the schedule, as it
 * might drop a deleted one in the background. Fails with `message` only while
 * a dashboard that answered still lists it: a read that failed or hung fails
 * with that instead, so an outage never passes for the bug `message` names. */
export async function waitForHomeToDrop(
  page: Page,
  schedule: Schedule,
  message: string,
) {
  let last = NO_ANSWER;
  let reading: Promise<string> | undefined;
  try {
    await expect
      .poll(
        async () => {
          last = NO_ANSWER;
          reading = homeListing(page, schedule);
          last = await reading;
          return last;
        },
        { message, timeout: 10_000, intervals: [1_000] },
      )
      .toBe("not listed");
  } catch (error) {
    // The deadline can cut short a read the dashboard is answering as usual,
    // so let that read finish, within its own timeout, and judge its answer.
    if (last === NO_ANSWER && reading) last = await reading;
    if (last === "not listed") return;
    if (last === "listed") throw error;
    throw new Error(
      `Home's dashboard should answer while the test waits for it to drop the schedule, but its last read ${last}`,
    );
  }
}

/** The card's group for the workflow: the one whose header links to its
 * Library page, whatever name the group is given. */
export function workflowGroup(card: Locator, workflow: Workflow) {
  return card.getByRole("article").filter({
    has: card.page().locator(`a[href="${workflowLink(workflow)}"]`),
  });
}

/** A run's row in a group, by the run it opens. */
export function runRow(group: Locator, runID: string) {
  return group.locator(`a[href$="activeItem=${runID}"]`);
}

/** Whether Home marks the run failed. A failed run's row says "Failed"; one
 * whose steps failed says how many instead, and a plain completion has no
 * mark. */
export async function markedFailedOnHome(row: Locator) {
  return (await row.getByText("Failed", { exact: true }).count()) > 0;
}

/** A run's status as the Library's task list shows it: "Task completed" is
 * "completed". */
export async function statusInLibrary(page: Page, runID: string) {
  const status = page
    .getByTestId(`library-run-item-${runID}`)
    .getByRole("img", { name: /^Task / });
  await expect(status, "the Library should list the run").toBeVisible();
  return ((await status.getAttribute("aria-label")) ?? "").replace(
    /^Task /,
    "",
  );
}

/** Who each group listing `title` belongs to: "the workflow" for the
 * workflow's own group, otherwise the group's name. */
export function groupsListing(
  card: Locator,
  workflow: Workflow,
  title: string,
) {
  return card
    .getByRole("article")
    .filter({ has: card.page().getByText(title, { exact: true }) })
    .evaluateAll(
      (groups, link) =>
        groups.map((group) =>
          group.querySelector(`a[href="${link}"]`)
            ? "the workflow"
            : (group.getAttribute("aria-label") ?? "a group with no name"),
        ),
      workflowLink(workflow),
    );
}

export function issue(number: number) {
  return {
    type: "issue",
    description: `https://github.com/Significant-Gravitas/AutoGPT/issues/${number}`,
  };
}

function workflowLink(workflow: Workflow) {
  return `/library/agents/${workflow.libraryAgentID}`;
}

function isScheduleCreate(workflow: Workflow) {
  return (response: Response) =>
    response.request().method() === "POST" &&
    new URL(response.url()).pathname.endsWith(
      `/api/internal/graphs/${workflow.graphID}/schedules`,
    );
}

function isHomeRead(response: Response) {
  return (
    response.request().method() === "GET" &&
    new URL(response.url()).pathname.endsWith("/api/internal/home")
  );
}

/** What one read of Home's dashboard found: "listed", "not listed", or how
 * the read went wrong ("failed with 503", "failed: <error>", "hung for more
 * than 15 s"). Never throws. */
async function homeListing(page: Page, schedule: Schedule) {
  try {
    const response = await page.request.get("/api/proxy/api/internal/home", {
      timeout: HOME_READ_TIMEOUT_MS,
    });
    if (!response.ok()) return `failed with ${response.status()}`;
    const home = (await response.json()) as HomeDashboard;
    return listsSchedule(home, schedule) ? "listed" : "not listed";
  } catch (error) {
    if (error instanceof errors.TimeoutError) {
      return `hung for more than ${HOME_READ_TIMEOUT_MS / 1_000} s`;
    }
    return `failed: ${errorLine(error)}`;
  }
}

async function attempt<T>(failures: string[], action: () => Promise<T>) {
  try {
    return await action();
  } catch (error) {
    failures.push(errorLine(error));
    return undefined;
  }
}

function errorLine(error: unknown) {
  const message = error instanceof Error ? error.message : String(error);
  return message.split("\n")[0];
}

function listsSchedule(home: HomeDashboard, schedule: Schedule) {
  return (home.recent_work?.groups ?? []).some((group) =>
    (group.items ?? []).some(
      (item) => item.category === "schedule" && item.title === schedule.name,
    ),
  );
}
