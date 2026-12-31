"use client";

import {
  getAdminGetATeamOrganizationSPlan,
  getAdminGetOrganizationAccess,
  useDeleteAdminDisableATeamOrganizationSAccess,
  useDeleteAdminDisableOrganizationAccess,
  usePutAdminSetATeamOrganizationSPlan,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import { okData } from "@/app/api/helpers";
import { useRef } from "react";
import { describeFailure, isRefusal } from "../../failures";
import { isCanceled, keepPlan } from "../../plan";
import { loadWaitingSetups } from "../CustomerSetups/useWaitingSetups";
import { getOwnerAccess } from "./helpers";

type Step = "plan" | "organization" | "account";

interface Args {
  org: OrgPlanSummary;
  plan: OrgPlanView;
  ownerGoesToo: boolean;
}

/** The steps of taking a setup back, one after the other. */
export function useTakeBackSteps({ org, plan, ownerGoesToo }: Args) {
  const planMutation = usePutAdminSetATeamOrganizationSPlan();
  const orgMutation = useDeleteAdminDisableATeamOrganizationSAccess();
  const accountMutation = useDeleteAdminDisableOrganizationAccess();
  // Sent and not refused, in this try or in one before it. A step whose answer
  // was lost may be done, and a no to the next try doesn't undo it.
  const maybeDone = useRef(new Set<Step>());

  async function take(step: Step, request: () => Promise<unknown>) {
    try {
      await request();
    } catch (error) {
      if (!isRefusal(error)) maybeDone.current.add(step);
      throw error;
    }
    maybeDone.current.add(step);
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

  // Why it was left on after all, if it was.
  async function turnOwnerOff(userId: string) {
    // Asked again: the owner may have made another organization meanwhile, or
    // somebody else on the staff may have saved another setup for them.
    const [answer, waiting] = await Promise.all([
      getAdminGetOrganizationAccess(userId),
      loadWaitingSetups(),
    ]);
    const status = okData(answer);
    if (!status) throw new Error("The owner's access didn't load");
    const { goesToo, why } = getOwnerAccess(
      status,
      org.org_id,
      waiting.isWhole ? waiting.setups : undefined,
    );
    if (!goesToo) return why;
    await take("account", () => accountMutation.mutateAsync({ userId }));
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

  /** What was done and what wasn't, if a step failed, and why the owner keeps
   * what was to go. A step that failed but reads as done counts as done. */
  async function runSteps(): Promise<{ failed?: string; kept?: string }> {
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
        const forWhom = ownerGoesToo
          ? `${org.name} and for ${org.owner_email}`
          : org.name;
        return {
          failed: `The plan is canceled, but organizations ${isOn ? "are still on" : "may still be on"} for ${forWhom}.`,
        };
      }
      if (!isCanceled(now.plan)) {
        return {
          failed: `Organizations are off for ${org.name}, but its plan isn't canceled any more. Somebody may have started it again.`,
        };
      }
    }
    if (!org.owner_user_id || !ownerGoesToo) return {};
    try {
      return { kept: await turnOwnerOff(org.owner_user_id) };
    } catch (error) {
      const now = await read(getAdminGetOrganizationAccess(org.owner_user_id));
      if (now && !now.grant) return {};
      const isOn = changedNothing("account", error, now !== null);
      return {
        failed: `The plan is canceled and organizations are off for ${org.name}, but they ${isOn ? "are still on" : "may still be on"} for ${org.owner_email}.`,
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
