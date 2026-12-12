import { randomUUID } from "crypto";
import { expect, type Locator, type Page } from "@playwright/test";
import { withJourneyDatabase } from "./journey-database";

// The onboarding wizard as the hosted configuration shows it to a new user
// with a plan, and the suggested first tasks Home offers after it.

interface WizardStep {
  name: string;
  marker: (page: Page) => Locator;
  act: (page: Page) => Promise<void>;
  /** Shown on some builds only: the walk takes it when the wizard offers it. */
  optional?: boolean;
}

const WIZARD_STEPS: WizardStep[] = [
  {
    name: "the team",
    marker: (page) =>
      page.getByRole("heading", { name: "Your new team, ready on day one" }),
    act: (page) =>
      page.getByRole("button", { name: "Meet Otto", exact: true }).click(),
  },
  {
    name: "Otto",
    marker: (page) =>
      page.getByRole("heading", { name: "Meet Otto, your Head of AI." }),
    act: (page) =>
      page.getByRole("button", { name: "Next", exact: true }).click(),
  },
  {
    name: "the role",
    marker: (page) =>
      page.getByRole("heading", { name: "What best describes you?" }),
    act: async (page) => {
      await page.getByText("Engineering", { exact: false }).click();
      await page.getByRole("button", { name: "Next", exact: true }).click();
    },
  },
  {
    name: "the brain dump",
    marker: (page) =>
      page.getByRole("heading", { name: "Talk to me about your work" }),
    act: (page) =>
      page.getByRole("button", { name: "Skip for now", exact: true }).click(),
  },
  {
    name: "connecting a subscription",
    marker: (page) =>
      page.getByRole("heading", {
        name: "Already paying for an AI subscription?",
      }),
    act: (page) =>
      page.getByRole("button", { name: "Next", exact: true }).click(),
  },
  {
    // Offered once nothing is left to pay for, before the workspace is
    // prepared, since dev's #17656; a build without it goes straight on.
    name: "connecting tools",
    optional: true,
    marker: (page) => page.getByRole("heading", { name: "Connect your tools" }),
    act: (page) =>
      page.getByRole("button", { name: "Skip for now", exact: true }).click(),
  },
];

/**
 * Walks the onboarding wizard from its first step to Home, as a person with a
 * plan does on the hosted configuration: the team, Otto, the role
 * (Engineering), the brain dump skipped, no subscription to connect, and no
 * tools connected where the wizard offers them. Each step must give way to
 * the next; the walk fails naming the step it was on.
 */
export async function walkOnboardingWizard(page: Page) {
  await page.goto("/onboarding");
  const preparing = page.getByText("Preparing your workspace", {
    exact: false,
  });
  const prepared = preparing
    .or(page.getByTestId("profile-popout-menu-trigger"))
    .first();
  for (const step of WIZARD_STEPS) {
    const marker = step.marker(page);
    if (step.optional) {
      await expect(
        marker.or(prepared).first(),
        `the wizard should show ${step.name} or prepare the workspace`,
      ).toBeVisible({ timeout: 30_000 });
      if (!(await marker.isVisible())) continue;
    }
    await expect(marker, `the wizard should show ${step.name}`).toBeVisible({
      timeout: 30_000,
    });
    await step.act(page);
    await expect(
      marker,
      `the wizard should move on from ${step.name}`,
    ).toBeHidden({ timeout: 30_000 });
  }
  await expect(prepared, "the wizard should prepare the workspace").toBeVisible(
    { timeout: 30_000 },
  );
  await page.waitForURL(/\/home/, { timeout: 60_000 });
}

/** Skips Home's first-visit tour, as a person does. */
export async function skipHomeTour(page: Page) {
  const skip = page.getByRole("button", { name: "Skip tour", exact: true });
  await expect(skip, "Home's first visit opens its tour").toBeVisible({
    timeout: 30_000,
  });
  await skip.click();
  await expect(skip).toBeHidden();
}

export interface SuggestionSeed {
  title: string;
  /** Sent as the person's first message when they pick it. */
  prompt: string;
  /** Why it is offered, as the plan words it ("Because ..."). */
  why?: string;
  /** The finished ask and what the customer will get, as the plan job
   *  stores them with tasks on; an idea stored before has neither. */
  ask?: string;
  gets?: { label: string; detail: string }[];
}

/**
 * Makes `seed` the user's one suggested first task, Otto's, in place of what
 * the wizard suggested: the prompt goes out as written, so a journey puts its
 * script's marker in it. The wizard must have finished (it writes the list).
 */
export async function seedSuggestedTask(userID: string, seed: SuggestionSeed) {
  await seedSuggestedTasks(userID, [seed]);
}

/** As `seedSuggestedTask`, for several suggestions, in the order given. */
export async function seedSuggestedTasks(
  userID: string,
  seeds: SuggestionSeed[],
) {
  const tasks = seeds.map((seed) => ({
    id: randomUUID(),
    title: seed.title,
    prompt: seed.prompt,
    icon: "sparkle",
    state: "open",
    ...(seed.why ? { why: seed.why } : {}),
    ...(seed.ask ? { ask: seed.ask } : {}),
    ...(seed.gets ? { gets: seed.gets } : {}),
  }));
  await withJourneyDatabase("seeding the suggested first tasks", async (db) => {
    const result = await db.query(
      `UPDATE platform."OnboardingBrainDump" SET "suggestedPrompts" = $2::jsonb
       WHERE "userId" = $1`,
      [userID, JSON.stringify(tasks)],
    );
    if (result.rowCount !== 1) {
      throw new Error(`no onboarding answers for ${userID} to seed`);
    }
  });
}

/** Home's suggested first tasks, under Otto's greeting. */
export function suggestedTasks(page: Page) {
  return page.getByRole("region", { name: "Suggested first tasks" });
}

/** The button that starts a suggested task with Otto. */
export function startSuggestion(page: Page, title: string) {
  return suggestedTasks(page).getByRole("button", {
    name: `Start with Otto: ${title}`,
    exact: true,
  });
}

/** The user's suggested tasks as stored: each title and state. */
export async function storedSuggestions(userID: string) {
  return withJourneyDatabase("reading the suggested tasks", async (db) => {
    const result = await db.query<{ suggestedPrompts: unknown }>(
      `SELECT "suggestedPrompts" FROM platform."OnboardingBrainDump"
       WHERE "userId" = $1`,
      [userID],
    );
    const tasks = (result.rows[0]?.suggestedPrompts ?? []) as {
      title: string;
      state: string;
      session_id: string | null;
    }[];
    return tasks.map((task) => ({
      title: task.title,
      state: task.state,
      session_id: task.session_id,
    }));
  });
}
