import { v4 as uuidv4 } from "uuid";
import { z } from "zod";

import type { DefaultOrgResponse } from "@/app/api/__generated__/models/defaultOrgResponse";
import type { WaitingPlanTerms } from "@/app/api/__generated__/models/waitingPlanTerms";
import { companyAboutSchema } from "@/components/contextual/CompanyAboutField/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { PLAN_LABEL } from "@/services/billing/subscription-plan";
import { formatPlanDay, RENEW_PLAN_URL } from "@/services/org-team/plan-status";

export const START_ORGANIZATION_PARAM = "organization";
export const START_ORGANIZATION = "new";

/** Home with the dialog open that starts an organization, or asks for a plan. */
export const START_ORGANIZATION_HREF = `/home?${START_ORGANIZATION_PARAM}=${START_ORGANIZATION}`;

/** Whether an organization starts only with a team plan. Not known counts as
 *  yes: nothing is then created without its plan, and one can be asked for. */
export function needsPlan(payment: {
  isPaymentEnabled: boolean;
  isError: boolean;
}) {
  return payment.isPaymentEnabled || payment.isError;
}

export const PLAN_READY = "Your team plan is ready.";

export interface StartOffer {
  kind: "plain" | "plan" | "ask";
  name: string;
  line?: string;
}

export const START_OFFERS: Record<StartOffer["kind"], StartOffer> = {
  plain: { kind: "plain", name: "Create organization" },
  plan: { kind: "plan", name: "Create organization", line: PLAN_READY },
  ask: {
    kind: "ask",
    name: "Ask for a team plan",
    line: "To work with other people. We set it up with you.",
  },
};

export const newOrganizationSchema = z.object({
  name: z
    .string()
    .trim()
    .min(1, "Enter a name.")
    .max(100, "Use 100 characters or fewer."),
  about: companyAboutSchema,
});

export type NewOrganizationValues = z.infer<typeof newOrganizationSchema>;

/** What was typed, and the plan they know: the one on the screen then. */
export interface OrganizationDraft {
  values: NewOrganizationValues;
  plan: WaitingPlan | null;
}

/** The team plan that starts with the organization its buyer creates. */
export interface WaitingPlan {
  /** The name the organization has to have, when the plan was set up for one. */
  name: string | null;
  /** What AutoGPT wrote about the company. */
  about: string | null;
  /** What it gives; null when that couldn't be read. */
  terms: WaitingPlanTerms | null;
}

export function toWaitingPlan(context: DefaultOrgResponse): WaitingPlan {
  return {
    name: context.team_plan_organization_name ?? null,
    about: context.team_plan_about ?? null,
    terms: context.team_plan_terms ?? null,
  };
}

/** `unchecked`: refused, and nobody can tell whether it was created before. */
export type CreatingState = "sending" | "unchecked" | null;

/** Tells one plan from another: they have no id here. A new text about the
 * company leaves it the same plan. */
export function planKey(plan: WaitingPlan | null) {
  if (!plan) return null;
  const { name, terms } = plan;
  return JSON.stringify([
    name,
    terms?.tier,
    terms?.seats,
    terms?.ends_at,
    terms?.credits,
  ]);
}

type ReadTerm = (terms: WaitingPlanTerms) => string | null;

/** What the plan gives, a row for each fact there is, with what it was in
 * `before`. One that changed always has its row, also when it is gone, or is
 * the credits where they aren't named otherwise. */
export function planFacts(
  terms: WaitingPlanTerms,
  hasCredits: boolean,
  before: WaitingPlanTerms | null = null,
) {
  function fact(name: string, read: ReadTerm, { ending = "", none = "" } = {}) {
    const now = read(terms);
    const was = before ? read(before) : now;
    const value = now === null ? none : now + ending;
    if (now !== was) return [{ name, value, was: was ?? none }];
    return now === null ? [] : [{ name, value, was: null }];
  }
  const credits = fact(
    "Credits",
    ({ credits }) => (credits > 0 ? formatCredits(credits) : null),
    { ending: ", included", none: "none" },
  );
  return [
    ...fact("Plan", ({ tier }) => `${PLAN_LABEL[tier] ?? "Team"} plan`),
    ...fact("Seats", ({ seats }) => String(seats), {
      ending: ", one is yours",
    }),
    ...fact("Last day", ({ ends_at }) => ends_at && formatPlanDay(ends_at), {
      none: "no end date",
    }),
    ...credits.filter(({ was }) => hasCredits || was !== null),
  ];
}

// 100 credits are a dollar.
function formatCredits(credits: number) {
  return (credits / 100).toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
  });
}

const LONGEST_NAME_ON_A_BUTTON = 24;

/** "Create Acme" once a name is typed that a button can hold. */
export function createLabel(name: string) {
  const fits = name !== "" && [...name].length <= LONGEST_NAME_ON_A_BUTTON;
  return `Create ${fits ? name : "organization"}`;
}

const SHORTEST_SLUG = 3;
const NUMBERED_TRIES = 5;

/**
 * Addresses to try for a name, in order: its own, numbered ones, and one
 * nobody has. The person never sees them.
 */
export function* slugsFor(name: string) {
  const slug = slugify(name);
  const base = slug.length >= SHORTEST_SLUG ? slug : "team";
  if (base === slug) yield base;
  for (let n = 2; base === slug && n <= NUMBERED_TRIES; n++) {
    yield withEnding(base, String(n));
  }
  // uuidv4({}) rather than crypto.randomUUID, which is missing on plain HTTP.
  yield withEnding(base, uuidv4({}).slice(0, 8));
}

const LONGEST_SLUG = 50;

function slugify(name: string) {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, LONGEST_SLUG)
      // The cut can leave a dash at the end, which the server refuses.
      .replace(/-+$/g, "")
  );
}

function withEnding(base: string, ending: string) {
  const start = base.slice(0, LONGEST_SLUG - ending.length - 1);
  return `${start.replace(/-+$/, "")}-${ending}`;
}

export function isSlugTaken(error: unknown) {
  return (
    error instanceof ApiError &&
    error.status === 400 &&
    /^Slug .* already in use/.test(error.message)
  );
}

/** The plan that was to start can't, or the account may not create one. */
export function isPlanRefusal(error: unknown): error is ApiError {
  return (
    error instanceof ApiError && (error.status === 409 || error.status === 403)
  );
}

/** Whether somebody has to look at the plan before they press again: nobody
 * starts one on terms that weren't on the screen. `latest` is missing when it
 * couldn't be read, `error` when nothing was sent. */
export function hasToCheck(
  shown: WaitingPlan,
  latest: WaitingPlan | undefined,
  error?: ApiError,
) {
  if (!shown.terms || (latest && !latest.terms)) return true;
  if (!latest) return false;
  // The code comes without a difference when it was saved again as it was.
  return (
    isOtherPlan(latest, shown) || error?.response?.code === "team_plan_changed"
  );
}

/** Whether `plan` gives something else than `known`, as far as both can be read. */
export function isOtherPlan(
  plan: WaitingPlan | null,
  known: WaitingPlan | null,
) {
  return !!plan?.terms && !!known?.terms && planKey(plan) !== planKey(known);
}

export const COULD_NOT_CREATE =
  "We couldn't create it. Check your connection and try again.";

export const PLAN_WITHDRAWN =
  "Your team plan was withdrawn while this page was open, so nothing was created. If you didn't expect that, reply to the person you bought it from.";

export const ALREADY_CREATED =
  "Your organization was already created, so we opened it.";

/** With the server's own reason where it gives one the person can act on. An
 * address isn't: they never see the one made for them. */
export function creationError(error: unknown) {
  const isTheirs =
    error instanceof ApiError &&
    error.status >= 400 &&
    error.status < 500 &&
    !isSlugTaken(error);
  return isTheirs && error.message
    ? `We couldn't create it. ${error.message}`
    : COULD_NOT_CREATE;
}

interface PlanAsk {
  company: string;
  people: string;
  email: string;
}

/** The email that asks AutoGPT for a team plan, already written. */
export function planAskMessage({ company, people, email }: PlanAsk) {
  const count = Number(people);
  const facts = [
    company.trim() && `Company: ${company.trim()}.`,
    Number.isInteger(count) && count >= 1 && `People: ${count}.`,
    `My account: ${email}.`,
  ];
  return `Hello, I'd like a team plan on AutoGPT. ${facts.filter(Boolean).join(" ")}`;
}

export function planAskHref(ask: PlanAsk) {
  const company = ask.company.trim();
  const subject = company ? `Team plan for ${company}` : "Team plan";
  return `${RENEW_PLAN_URL}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(planAskMessage(ask))}`;
}
