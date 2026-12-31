"use client";

import {
  getAdminGetATeamOrganizationSPlan,
  getAdminGetOrganizationAccess,
  useDeleteAdminDisableATeamOrganizationSAccess,
  usePostAdminDisableOrganizationAccessIfNothingElseNeedsIt,
  usePutAdminSetATeamOrganizationSPlan,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import { okData } from "@/app/api/helpers";
import { useRef } from "react";
import { describeFailure, isRefusal } from "../../failures";
import { isCanceled, keepPlan } from "../../plan";
import {
  describeOff,
  describeOwner,
  describeOwnerOff,
  type TakenBack,
} from "./helpers";

type Step = "plan" | "organization" | "account";

interface Args {
  org: OrgPlanSummary;
  plan: OrgPlanView;
}

/** The steps of taking a setup back, one after the other. */
export function useTakeBackSteps({ org, plan }: Args) {
  const planMutation = usePutAdminSetATeamOrganizationSPlan();
  const orgMutation = useDeleteAdminDisableATeamOrganizationSAccess();
  const accountMutation =
    usePostAdminDisableOrganizationAccessIfNothingElseNeedsIt();
  // Sent and not refused, in this try or in one before it. A step whose answer
  // was lost may be done, and a no to the next try doesn't undo it.
  const maybeDone = useRef(new Set<Step>());

  async function take<T>(step: Step, request: () => Promise<T>) {
    try {
      const answer = await request();
      maybeDone.current.add(step);
      return answer;
    } catch (error) {
      if (!isRefusal(error)) maybeDone.current.add(step);
      throw error;
    }
  }

  // Whether a step that failed left things as they were for sure.
  function changedNothing(step: Step, error: unknown, isReadAgain: boolean) {
    return isRefusal(error) && (isReadAgain || !maybeDone.current.has(step));
  }

  async function cancelPlan() {
    if (isCanceled(plan)) return;
    await take("plan", () =>
      planMutation.mutateAsync({
        orgId: org.org_id,
        data: keepPlan(plan, { status: OrgPlanInputStatus.canceled }),
      }),
    );
  }

  // The server decides under a lock whether anything else needs the owner's
  // access, and leaves it on then.
  async function takeFromOwner(userId: string) {
    const answer = okData(
      await take("account", () =>
        accountMutation.mutateAsync({ userId, data: { org_id: org.org_id } }),
      ),
    );
    if (!answer) throw new Error("The owner's answer has no result");
    return describeOwner(answer, org);
  }

  function describePlanFailure(error: unknown, now: OrgPlanSummary | null) {
    const isUnsure = !now && maybeDone.current.has("organization");
    const access = !(now ?? org).access_enabled
      ? `Organizations are off for ${org.name}.`
      : `Organizations ${isUnsure ? "may still be" : "are still"} on.`;
    const unknown = `No answer came, so it isn't known whether the plan was canceled. ${access}`;
    const why = describeFailure(error, unknown);
    return !isRefusal(error) || changedNothing("plan", error, now !== null)
      ? why
      : `${why} It isn't known whether the try before it canceled the plan.`;
  }

  /** For whom organizations are off now, or what was done and what wasn't if a
   * step failed. A step that failed but reads as done counts as done. */
  async function runSteps(): Promise<{ failed: string } | { done: TakenBack }> {
    try {
      await cancelPlan();
    } catch (error) {
      const now = await read(getAdminGetATeamOrganizationSPlan(org.org_id));
      if (!now || !isCanceled(now.plan)) {
        return { failed: describePlanFailure(error, now) };
      }
    }
    try {
      await take("organization", () =>
        orgMutation.mutateAsync({ orgId: org.org_id }),
      );
    } catch (error) {
      const now = await read(getAdminGetATeamOrganizationSPlan(org.org_id));
      if (!now || now.access_enabled) {
        const isOn = changedNothing("organization", error, now !== null);
        return {
          failed: `The plan is canceled, but organizations ${isOn ? "are still on" : "may still be on"} for ${org.name}.`,
        };
      }
      if (!isCanceled(now.plan)) {
        return {
          failed: `Organizations are off for ${org.name}, but its plan isn't canceled any more. Somebody may have started it again.`,
        };
      }
    }
    if (!org.owner_user_id) return { done: { text: describeOff(org) } };
    try {
      return { done: await takeFromOwner(org.owner_user_id) };
    } catch (error) {
      const now = await read(getAdminGetOrganizationAccess(org.owner_user_id));
      if (now && !now.grant) return { done: describeOwnerOff(now, org) };
      const soFar = `The plan is canceled and organizations are off for ${org.name}`;
      // Still on after a lost answer can be what the server decided, too.
      return {
        failed: changedNothing("account", error, now !== null)
          ? `${soFar}, but they are still on for ${org.owner_email}.`
          : `${soFar}. No answer came, so it isn't known whether ${org.owner_email} keeps them. Try again finds out.`,
      };
    }
  }

  return { runSteps };
}

async function read<T extends { status: number; data: unknown }>(
  request: Promise<T>,
) {
  try {
    return okData(await request) ?? null;
  } catch {
    return null;
  }
}
