import { expect, type Locator, type Page } from "@playwright/test";
import type { JourneyUser } from "./journey-user";
import type { Org } from "./organizations";

// Someone new joining a company's organization from its emailed invitation:
// signing up on its page, accepting there, then onboarding, all through the
// app as they would.

/** Opens the invitation signed out and creates the account it was sent to on
 * its page, which then asks whether they want to join. */
export async function signUpFromTheInvitation(
  page: Page,
  token: string,
  user: JourneyUser,
) {
  await page.goto(`/org/invite/${token}`);
  await expect(
    page.getByRole("heading", { name: "You have an invitation" }),
  ).toBeVisible({ timeout: 30_000 });
  await page.getByLabel("Email").fill(user.email);
  await page.getByLabel("Password", { exact: true }).fill(user.password);
  await page.getByRole("button", { name: "Create account" }).click();
}

/** Creates the account on the app's own sign-up page, as someone who found
 * the product does, which takes them into onboarding. */
export async function signUpThroughTheApp(page: Page, user: JourneyUser) {
  await page.goto("/signup");
  await page.getByLabel("Email").fill(user.email);
  await page.getByLabel("Password", { exact: true }).fill(user.password);
  await page.getByRole("button", { name: "Sign up" }).click();
  await expect(page).toHaveURL(/\/onboarding/, { timeout: 30_000 });
}

/** Joins on the invitation's page, reads the welcome, and goes on from it. */
export async function acceptTheInvitation(page: Page, org: Org) {
  await expect(
    page.getByRole("heading", { name: `Join ${org.name}?` }),
  ).toBeVisible({ timeout: 30_000 });
  // The button leaves out a name that is too long for it.
  await page
    .getByRole("button", { name: /^Join\b/ })
    .click({ timeout: 15_000 });
  await expect(
    page.getByRole("heading", { name: `You're in ${org.name}` }),
  ).toBeVisible({ timeout: 30_000 });
  await page
    .getByRole("button", { name: "Continue", exact: true })
    .click({ timeout: 15_000 });
  await expect(page).not.toHaveURL(/\/org\/invite\//, { timeout: 30_000 });
}

interface Step {
  name: string;
  shown: Locator;
  /** How a person moves on from it; none for the plan step, where they are
   * asked to pay. */
  pass?: () => Promise<void>;
}

/**
 * Goes through onboarding the way someone new does, whatever order its steps
 * come in, until it opens Home. Answers the steps it showed, in order. The
 * plan step ends the walk: past it is only paying.
 */
export async function walkThroughOnboarding(page: Page) {
  await expect(page).toHaveURL(/\/onboarding/, { timeout: 30_000 });
  const steps = onboardingSteps(page);
  const shown: string[] = [];
  for (;;) {
    const step = await nextStep(page, steps, shown);
    if (!step) return shown;
    shown.push(step.name);
    if (!step.pass) return shown;
    await step.pass();
    await expect(step.shown).toBeHidden({ timeout: 15_000 });
  }
}

function onboardingSteps(page: Page): Step[] {
  function heading(name: string | RegExp) {
    return page.getByRole("heading", { name });
  }
  // Bounded: the journeys set no action timeout.
  function press(name: string) {
    return () =>
      page
        .getByRole("button", { name, exact: true })
        .first()
        .click({ timeout: 15_000 });
  }
  return [
    {
      name: "team",
      shown: heading("Your new team, ready on day one"),
      pass: press("Meet Otto"),
    },
    {
      name: "autopilot",
      shown: heading("Meet Otto, your Head of AI."),
      pass: press("Next"),
    },
    {
      name: "role",
      shown: heading("What best describes you?"),
      pass: async () => {
        await page
          .getByRole("button", { name: "Engineering", exact: true })
          .click({ timeout: 15_000 });
        await press("Next")();
      },
    },
    {
      name: "brain dump",
      shown: heading(/^(Talk|Write) to me about your work$/),
      pass: press("Skip for now"),
    },
    // A LOCAL build's (CI's) step for connecting an AI subscription of one's
    // own; a hosted build has none.
    {
      name: "connect",
      shown: heading("Already paying for an AI subscription?"),
      pass: press("Next"),
    },
    {
      name: "connect tools",
      shown: heading("Connect your tools"),
      pass: press("Skip for now"),
    },
    { name: "plan", shown: page.getByTestId("plan-panel") },
  ];
}

// The step on screen, or null once onboarding has opened another page.
// Between steps, and while the workspace is prepared, nothing matches: that
// screen can wait 30 s for the plan, then 15 s for its hire.
const STEP_WITHIN_MS = 120_000;

async function nextStep(page: Page, steps: Step[], shown: string[]) {
  let current: Step | null = null;
  await expect
    .poll(
      async () => {
        if (!new URL(page.url()).pathname.startsWith("/onboarding")) {
          current = null;
          return "left";
        }
        for (const step of steps) {
          if (await step.shown.isVisible()) {
            current = step;
            return step.name;
          }
        }
        return "waiting";
      },
      {
        message: `onboarding should show a step it has, or open Home (after: ${shown.join(", ") || "none"})`,
        timeout: STEP_WITHIN_MS,
      },
    )
    .not.toBe("waiting");
  return current as Step | null;
}
