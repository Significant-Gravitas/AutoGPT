import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { unsavedWorkSentence } from "../plan-line-words";

const PLAN: OrgPlanResponse = {
  org_id: "org-acme",
  state: "ended",
  tier: "BUSINESS",
  ends_at: new Date("2026-12-21T00:00:00Z"),
  full_access_until: null,
  seats: null,
  seats_in_use: null,
  owner_name: "Dana",
  can_renew: false,
};

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date("2026-12-23T12:00:00Z"));
});

afterEach(() => {
  vi.useRealTimers();
});

test.each([
  ["ended", "Acme's plan ended on Dec 20"],
  ["canceled", "Acme's plan was canceled"],
  ["none", "Acme has no plan yet"],
] as const)(
  "says where unsaved work stays with a plan that is %s",
  (state, why) => {
    const plan = { ...PLAN, state };
    expect(unsavedWorkSentence(plan, "Acme", "changes")).toBe(
      `${why}, so your changes can't be saved. They stay in this browser for up to a day.`,
    );
    expect(unsavedWorkSentence(plan, "Acme", "workflow")).toBe(
      `${why}, so this workflow can't be saved. It stays in this tab for up to a day.`,
    );
  },
);
