"use client";

import {
  getAdminGetOrganizationAccess,
  useDeleteAdminDisableATeamOrganizationSAccess,
  useDeleteAdminDisableOrganizationAccess,
  useGetAdminGetOrganizationAccess,
  usePutAdminSetATeamOrganizationSPlan,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { okData } from "@/app/api/helpers";
import { useStaffToast } from "../../useStaffToast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { formatDollars } from "../../dollars";
import { describeFailure, isRefusal } from "../../failures";
import { isCanceled, keepPlan } from "../../plan";
import { refreshSetups } from "../../refresh";
import { useSending } from "../../useSending";
import { possessive } from "../CustomerSetups/names";
import { loadWaitingSetups } from "../CustomerSetups/useWaitingSetups";
import { getOwnerAccess } from "./helpers";

interface Args {
  org: OrgPlanSummary;
  plan: OrgPlanView;
  setups: PendingCustomerSetup[] | undefined;
  onClose: () => void;
}

/** Undoes a setup that reached the wrong account, a step at a time. Doing a
 * step twice changes nothing, so a try after a failure does them all again. */
export function useTakeBack({ org, plan, setups, onClose }: Args) {
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const planMutation = usePutAdminSetATeamOrganizationSPlan();
  const orgMutation = useDeleteAdminDisableATeamOrganizationSAccess();
  const accountMutation = useDeleteAdminDisableOrganizationAccess();
  const [error, setError] = useState<string | null>(null);
  const ownerID = org.owner_user_id;
  const statusQuery = useGetAdminGetOrganizationAccess(ownerID ?? "", {
    query: { select: okData, enabled: ownerID !== null, staleTime: 0 },
  });
  const ownerAccess = statusQuery.data
    ? getOwnerAccess(statusQuery.data, org.org_id, setups)
    : { goesToo: false };

  async function cancelPlan() {
    if (isCanceled(plan)) return;
    await planMutation.mutateAsync({
      orgId: org.org_id,
      data: keepPlan(plan, { status: OrgPlanInputStatus.canceled }),
    });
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
    await accountMutation.mutateAsync({ userId });
  }

  function takeBack() {
    void send(async () => {
      setError(null);
      try {
        const { failed, kept } = await runSteps();
        if (failed) {
          setError(failed);
          return;
        }
        const left =
          org.balance > 0
            ? ` ${formatDollars(org.balance)} of credits are still in its balance.`
            : "";
        toast({
          title: `Took back ${possessive(org.name)} setup.`,
          description: `Its plan is canceled and organizations are off.${kept ? ` ${kept}` : ""}${left}`,
          variant: "success",
        });
        onClose();
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  // What was done and what wasn't, if a step failed, and why the owner keeps
  // what was to go.
  async function runSteps(): Promise<{ failed?: string; kept?: string }> {
    try {
      await cancelPlan();
    } catch (planError) {
      return {
        failed: describeFailure(
          planError,
          "No answer came, so it isn't known whether the plan was canceled. Organizations are still on.",
        ),
      };
    }
    try {
      await orgMutation.mutateAsync({ orgId: org.org_id });
    } catch (orgError) {
      const forWhom = ownerAccess.goesToo
        ? `${org.name} and for ${org.owner_email}`
        : org.name;
      return {
        failed: `The plan is canceled, but organizations ${isRefusal(orgError) ? "are still on" : "may still be on"} for ${forWhom}.`,
      };
    }
    if (!ownerID || !ownerAccess.goesToo) return {};
    try {
      return { kept: await turnOwnerOff(ownerID) };
    } catch (ownerError) {
      return {
        failed: `The plan is canceled and organizations are off for ${org.name}, but they ${isRefusal(ownerError) ? "are still on" : "may still be on"} for ${org.owner_email}.`,
      };
    }
  }

  return {
    ownerAccess,
    isLoading: statusQuery.isLoading,
    isError: statusQuery.isError,
    retry: () => void statusQuery.refetch(),
    error,
    isSending,
    takeBack,
  };
}
