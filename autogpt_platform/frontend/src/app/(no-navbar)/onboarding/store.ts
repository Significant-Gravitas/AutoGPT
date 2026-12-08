import { create } from "zustand";
import type { OnboardingWizardProgress } from "@/app/api/__generated__/models/onboardingWizardProgress";
import { cleanWizardText, stepKey, type WizardStepKey } from "./progress";

export const MAX_PAIN_POINT_SELECTIONS = 3;
export type Step = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9;
// The longest layout is self-hosted with the plan, connect, and connectTools
// steps, plus the sign-in access step for a Microsoft or Google account.
export const MAX_STEP: Step = 9;

// Every step the wizard can show, numbered for one deployment. Optional
// steps are absent rather than zero so `currentStep === steps.team` can
// never match by accident.
export interface StepLayout {
  access?: number;
  team?: number;
  autopilot?: number;
  role: number;
  /** The brain dump. Absent when the interview takes its place. */
  painPoints?: number;
  /** The typed interview with Otto, in the brain dump's place. */
  interview?: number;
  /** Retired with the plan step. Never laid out; saved progress from before
   *  may still name it, and resuming skips over it. */
  hire?: number;
  /** The plan + trial step, or the plan alone without a paywall. The key
   *  stays `subscription`: Stripe's return URLs and the step's analytics
   *  name it. */
  subscription?: number;
  connect?: number;
  /** Strictly post-paywall tool connection step using recommended + inbox picks. */
  connectTools?: number;
  preparing: number;
}

/**
 * Every step, in the order the wizard shows it unless an experiment reorders
 * it (the `onboarding-step-order` flag). The sign-in access step leads: right
 * after signing up, the provider's session is fresh, so connecting takes one
 * click.
 */
export const DEFAULT_STEP_ORDER: readonly WizardStepKey[] = [
  "access",
  "team",
  "autopilot",
  "role",
  "painPoints",
  "subscription",
  "connect",
  "connectTools",
  "preparing",
];

/**
 * The order an experiment asks for: the steps it names lead, in its order,
 * and the rest follow in the default order. It only moves steps, since
 * `buildStepLayout` decides which ones show. Preparing always comes last, and
 * anything that is not a step name is ignored. With the paywall on, the
 * access step always follows the subscription step: connecting a service
 * needs a plan, which a new account only has once it has subscribed.
 */
export function resolveStepOrder(
  requested: unknown,
  { paywall = false }: { paywall?: boolean } = {},
): WizardStepKey[] {
  const leading: WizardStepKey[] = [];
  for (const key of Array.isArray(requested) ? requested : []) {
    if (isMovableStep(key) && !leading.includes(key)) leading.push(key);
  }
  const order = [
    ...leading,
    ...DEFAULT_STEP_ORDER.filter((key) => !leading.includes(key)),
  ];
  if (!paywall || order.indexOf("access") > order.indexOf("subscription")) {
    return order;
  }
  const rest = order.filter((key) => key !== "access");
  const after = rest.indexOf("subscription") + 1;
  return [...rest.slice(0, after), "access", ...rest.slice(after)];
}

function isMovableStep(key: unknown): key is WizardStepKey {
  return (
    key !== "preparing" &&
    key !== "connectTools" &&
    DEFAULT_STEP_ORDER.some((step) => step === key)
  );
}

export function buildStepLayout({
  hasPaywall = false,
  hasPlan = false,
  hasConnect = false,
  hasConnectTools = false,
  hasAccess = false,
  hasInterview = false,
  order = DEFAULT_STEP_ORDER,
}: {
  hasPaywall?: boolean;
  /** The plan alone, for a deployment with no paywall configured. */
  hasPlan?: boolean;
  hasConnect?: boolean;
  /** Post-paywall tool connection step. Never shown while a paywall is active. */
  hasConnectTools?: boolean;
  /** The account signed up with a provider whose data it can also connect. */
  hasAccess?: boolean;
  /** The typed interview with Otto, in the brain dump's place. */
  hasInterview?: boolean;
  order?: readonly WizardStepKey[];
}): StepLayout {
  const shown = order
    // The interview holds the brain dump's place, wherever the order puts it.
    .map((key) => (hasInterview && key === "painPoints" ? "interview" : key))
    .filter((key) => {
      if (key === "access") return hasAccess;
      if (key === "hire") return false;
      if (key === "subscription") return hasPaywall || hasPlan;
      if (key === "connect") return !hasPaywall && hasConnect;
      if (key === "connectTools") return !hasPaywall && hasConnectTools;
      return true;
    });
  const layout: Partial<Record<keyof StepLayout, number>> = {};
  shown.forEach((key, index) => {
    layout[key] = index + 1;
  });
  return layout as StepLayout;
}

export const PAYWALL_LAST_STEPS = buildStepLayout({ hasPaywall: true });
export const NO_PAYWALL_STEPS = buildStepLayout({ hasPlan: true });

interface OnboardingWizardState {
  currentStep: Step;
  userID: string | null;
  completedSteps: WizardStepKey[];
  flushProgress: (() => Promise<void>) | null;
  // The numbering in force for this session, set by the page hook once the
  // flags resolve; steps that need to name another step (the paywall's
  // Stripe return URLs) read it from here.
  steps: StepLayout;
  role: string;
  otherRole: string;
  painPoints: string[];
  otherPainPoint: string;
  selectedPlan: string | null;
  selectedBilling: "monthly" | "yearly";
  hasUserSelectedBilling: boolean;
  selectedCountryCode: string;
  /** Written by the retired hire step; kept so saved progress keeps its
   * shape. The plan's team is hired on the preparing screen instead. */
  hiredTemplateIds: string[];
  /** True while the current step is mid-flight (e.g. the brain dump is
   * being processed) — navigation away must be blocked. Transient, never
   * persisted. */
  isStepBusy: boolean;
  setStepBusy(busy: boolean): void;
  /** The current step's own Back, when it has one: the page's Back calls it
   * in place of going to the previous step. Transient, never persisted. */
  stepBack: (() => void) | null;
  setStepBack(back: (() => void) | null): void;
  setSteps(steps: StepLayout): void;
  setRole(role: string): void;
  setOtherRole(otherRole: string): void;
  togglePainPoint(painPoint: string): void;
  setOtherPainPoint(otherPainPoint: string): void;
  setSelectedPlan(plan: string | null): void;
  setSelectedBilling(billing: "monthly" | "yearly"): void;
  applyPricingExperimentBilling(billing: "monthly" | "yearly"): void;
  setSelectedCountryCode(code: string): void;
  nextStep(): void;
  prevStep(): void;
  goToStep(step: Step): void;
  reset(): void;
}

export const useOnboardingWizardStore = create<OnboardingWizardState>()(
  (set) => ({
    currentStep: 1,
    userID: null,
    completedSteps: [],
    flushProgress: null,
    steps: PAYWALL_LAST_STEPS,
    role: "",
    otherRole: "",
    painPoints: [],
    otherPainPoint: "",
    selectedPlan: null,
    selectedBilling: "monthly",
    hasUserSelectedBilling: false,
    selectedCountryCode: "US",
    hiredTemplateIds: [],
    isStepBusy: false,
    setStepBusy(busy) {
      set({ isStepBusy: busy });
    },
    stepBack: null,
    setStepBack(back) {
      set({ stepBack: back });
    },
    setSteps(steps) {
      set({ steps });
    },
    setRole(role) {
      set({ role: cleanWizardText(role, 100) });
    },
    setOtherRole(otherRole) {
      set({ otherRole: cleanWizardText(otherRole, 100) });
    },
    togglePainPoint(painPoint) {
      set((state) => {
        const exists = state.painPoints.includes(painPoint);
        if (!exists && state.painPoints.length >= MAX_PAIN_POINT_SELECTIONS)
          return state;
        return {
          painPoints: exists
            ? state.painPoints.filter((p) => p !== painPoint)
            : [...state.painPoints, painPoint],
        };
      });
    },
    setOtherPainPoint(otherPainPoint) {
      set({ otherPainPoint: cleanWizardText(otherPainPoint, 2000) });
    },
    setSelectedPlan(plan) {
      set({ selectedPlan: plan });
    },
    setSelectedBilling(billing) {
      set({ selectedBilling: billing, hasUserSelectedBilling: true });
    },
    applyPricingExperimentBilling(billing) {
      set((state) =>
        state.hasUserSelectedBilling ? state : { selectedBilling: billing },
      );
    },
    setSelectedCountryCode(code) {
      set({ selectedCountryCode: code });
    },
    nextStep() {
      set((state) => ({
        currentStep: Math.min(MAX_STEP, state.currentStep + 1) as Step,
        completedSteps: Array.from(
          new Set([
            ...state.completedSteps,
            stepKey(state.steps, state.currentStep),
          ]),
        ),
      }));
    },
    prevStep() {
      set((state) => ({
        currentStep: Math.max(1, state.currentStep - 1) as Step,
      }));
    },
    goToStep(step) {
      set({ currentStep: step });
    },
    reset() {
      set({
        currentStep: 1,
        userID: null,
        completedSteps: [],
        flushProgress: null,
        isStepBusy: false,
        stepBack: null,
        role: "",
        otherRole: "",
        painPoints: [],
        otherPainPoint: "",
        selectedPlan: null,
        selectedBilling: "monthly",
        hasUserSelectedBilling: false,
        selectedCountryCode: "US",
        hiredTemplateIds: [],
      });
    },
  }),
);

export function snapshotProgress(): OnboardingWizardProgress {
  const state = useOnboardingWizardStore.getState();
  return {
    version: 1,
    currentStep: stepKey(state.steps, state.currentStep),
    completedSteps: state.completedSteps,
    role: state.role,
    otherRole: state.otherRole,
    painPoints: state.painPoints,
    otherPainPoint: state.otherPainPoint,
    selectedBilling: state.selectedBilling,
    hasUserSelectedBilling: state.hasUserSelectedBilling,
    selectedCountryCode: state.selectedCountryCode,
    hiredTemplateIds: state.hiredTemplateIds,
  };
}
