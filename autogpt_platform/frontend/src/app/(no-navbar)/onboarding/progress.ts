import type { OnboardingWizardProgress } from "@/app/api/__generated__/models/onboardingWizardProgress";
import type { Step, StepLayout } from "./store";
import { z } from "zod";
import { normalizeOnboardingProfile } from "./helpers";

export type WizardStepKey = keyof StepLayout;
const STEP_KEYS: WizardStepKey[] = [
  "access",
  "team",
  "autopilot",
  "role",
  "painPoints",
  "interview",
  "hire",
  "subscription",
  "connect",
  "connectTools",
  "preparing",
];

export function stepKey(steps: StepLayout, step: number): WizardStepKey {
  return STEP_KEYS.find((key) => steps[key] === step) ?? "role";
}

export function orderedSteps(steps: StepLayout) {
  return STEP_KEYS.filter((key) => steps[key] !== undefined).sort(
    (a, b) => steps[a]! - steps[b]!,
  );
}

const stepSchema = z.enum([
  "access",
  "team",
  "autopilot",
  "role",
  "painPoints",
  "interview",
  "hire",
  "subscription",
  "connect",
  "connectTools",
  "preparing",
]);
function isAllowedCharacter(character: string) {
  const code = character.charCodeAt(0);
  return (
    (code >= 32 && code !== 127) || code === 9 || code === 10 || code === 13
  );
}

export function cleanWizardText(value: string, limit: number) {
  return Array.from(value).filter(isAllowedCharacter).join("").slice(0, limit);
}

function wizardText(max: number, min = 0) {
  return z
    .string()
    .min(min)
    .max(max)
    .refine((value) => Array.from(value).every(isAllowedCharacter));
}

const progressSchema = z
  .object({
    version: z.literal(1),
    currentStep: stepSchema,
    completedSteps: z.array(stepSchema).max(9),
    role: wizardText(100),
    otherRole: wizardText(100),
    painPoints: z.array(wizardText(200, 1)).max(20),
    otherPainPoint: wizardText(2000),
    selectedBilling: z.enum(["monthly", "yearly"]),
    hasUserSelectedBilling: z.boolean(),
    selectedCountryCode: z.string().regex(/^[A-Z]{2}$/),
    hiredTemplateIds: z.array(wizardText(128, 1)).max(100),
  })
  .strict();

export function readProgress(value: unknown): OnboardingWizardProgress | null {
  const result = progressSchema.safeParse(value);
  return result.success ? result.data : null;
}

// The brain dump and the interview are one slot in the wizard: done in one is
// done in the other, and a draft saved on one resumes on the other when the
// layout holds only the other.
const ONE_SLOT: [WizardStepKey, WizardStepKey][] = [
  ["painPoints", "interview"],
  ["interview", "painPoints"],
];

function inLayout(key: WizardStepKey | undefined, steps: StepLayout) {
  if (!key) return undefined;
  if (steps[key] !== undefined) return key;
  const twin = ONE_SLOT.find(([one]) => one === key)?.[1];
  return twin && steps[twin] !== undefined ? twin : undefined;
}

// The progress to save from a layout built without its flags' answers: a
// place on a step standing in for its one-slot twin is saved as the twin's,
// so the next load puts the person on whichever of the two its layout holds.
export function placeToSave(
  progress: OnboardingWizardProgress,
  steps: StepLayout,
): OnboardingWizardProgress {
  const twin = ONE_SLOT.find(([one]) => one === progress.currentStep)?.[1];
  if (!twin || steps[twin] !== undefined) return progress;
  return { ...progress, currentStep: twin };
}

export function resumeStep({
  progress,
  steps,
  requestedStep,
  hasPaywall = true,
}: {
  progress: OnboardingWizardProgress | null;
  steps: StepLayout;
  requestedStep?: string | null;
  /** False when the `subscription` slot is the plan alone, with nothing to
   *  pay: then a draft that got past it can resume past it. */
  hasPaywall?: boolean;
}): Step {
  const order = orderedSteps(steps);
  const completed = new Set(progress?.completedSteps ?? []);
  for (const [key, twin] of ONE_SLOT) {
    if (completed.has(key)) completed.add(twin);
  }
  // Payment must be confirmed by the subscription query, never by draft data
  // or a success query parameter. A confirmed plan removes this layout slot.
  if (hasPaywall) completed.delete("subscription");
  if (progress && !normalizeOnboardingProfile(progress).role.trim())
    completed.delete("role");
  const ceilingKey = order.find((key) => !completed.has(key)) ?? "preparing";
  const ceiling = steps[ceilingKey]!;
  const requested = order.find((key) => key === requestedStep);
  const saved = inLayout(progress?.currentStep, steps);
  const target = requested ?? saved ?? ceilingKey;
  return Math.min(steps[target]!, ceiling) as Step;
}

export function progressStorageKey(userID: string) {
  return `autogpt:onboarding-progress:${userID}`;
}

export function readLocalProgress(userID: string) {
  try {
    const value = JSON.parse(
      localStorage.getItem(progressStorageKey(userID)) ?? "null",
    );
    const progress = readProgress(value?.progress);
    return progress && Number.isInteger(value.revision) && value.revision >= 0
      ? {
          progress,
          pending: value.pending === true,
          revision: value.revision as number,
        }
      : null;
  } catch {
    return null;
  }
}

export function writeLocalProgress(
  userID: string,
  progress: OnboardingWizardProgress,
  pending: boolean,
  revision: number,
) {
  try {
    localStorage.setItem(
      progressStorageKey(userID),
      JSON.stringify({ progress, pending, revision }),
    );
    return true;
  } catch {
    return false;
  }
}

export function clearLocalProgress(userID: string) {
  try {
    localStorage.removeItem(progressStorageKey(userID));
  } catch {
    // A confirmed server completion still prevents re-entering the wizard.
  }
}

export function sameProgress(
  left: OnboardingWizardProgress,
  right: OnboardingWizardProgress | null,
) {
  return (
    JSON.stringify(readProgress(left)) === JSON.stringify(readProgress(right))
  );
}
