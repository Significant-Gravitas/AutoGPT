import { expect, type Locator, type Page } from "@playwright/test";
import { waitForAgentPageLoad } from "../pages/library.page";
import type { Workflow } from "./credentials";

// A schedule's view in its workflow's Library page, as the schedules journey
// reads and acts on it.

/** Opens the schedule's view from its workflow's Library page, as a person
 * does: the Scheduled tab, then the schedule. */
export async function openScheduleInLibrary(
  page: Page,
  workflow: Workflow,
  name: string,
) {
  await page.goto(`/library/agents/${workflow.libraryAgentID}`);
  await waitForAgentPageLoad(page);
  await page.getByRole("tab", { name: /^Scheduled\b/ }).click();
  await scheduledList(page).getByText(name, { exact: true }).first().click();
  await expect(page.getByText("Next run", { exact: true })).toBeVisible();
}

/** The workflow's schedules, as its Scheduled tab lists them. */
export function scheduledList(page: Page) {
  return page.getByRole("tabpanel", { name: /^Scheduled\b/ });
}

/** The schedule view's notice that its runs are being skipped. */
export function skippedRunsNotice(page: Page) {
  return page
    .getByRole("alert")
    .filter({ hasText: "This schedule is skipping its runs" });
}

/** The Library's tab of a workflow's tasks. */
export function tasksTab(page: Page) {
  return page.getByRole("tab", { name: /^Tasks\b/ });
}

/** A task's status in the Library's task list, in a row or anywhere in it,
 * as it reads out: "Task completed", "Task failed". */
export function taskStatus(scope: Page | Locator, status: string) {
  return scope.getByRole("img", { name: `Task ${status}`, exact: true });
}

export function editScheduleDialog(page: Page) {
  return page.getByRole("dialog", { name: "Edit Schedule", exact: true });
}

/** Deletes the schedule whose view is open, from that view. */
export async function deleteOpenSchedule(page: Page) {
  await page
    .getByRole("button", { name: "Delete schedule", exact: true })
    .first()
    .click();
  await page
    .getByRole("dialog", { name: "Delete schedule", exact: true })
    .getByRole("button", { name: "Delete Schedule", exact: true })
    .click();
}
