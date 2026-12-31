"use client";

import { useGetAdminGetOrganizationAccess } from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { okData } from "@/app/api/helpers";
import { useStaffToast } from "../../useStaffToast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { formatDollars } from "../../dollars";
import { refreshSetups } from "../../refresh";
import { useSending } from "../../useSending";
import { possessive } from "../CustomerSetups/names";
import { getOwnerAccess } from "./helpers";
import { useTakeBackSteps } from "./useTakeBackSteps";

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
  const [error, setError] = useState<string | null>(null);
  const ownerID = org.owner_user_id;
  const statusQuery = useGetAdminGetOrganizationAccess(ownerID ?? "", {
    query: { select: okData, enabled: ownerID !== null, staleTime: 0 },
  });
  const ownerAccess = statusQuery.data
    ? getOwnerAccess(statusQuery.data, org.org_id, setups)
    : { goesToo: false };

  const { runSteps } = useTakeBackSteps({
    org,
    plan,
    ownerGoesToo: ownerAccess.goesToo,
  });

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
          title: `Took back ${possessive(org.name)} ${org.from_setup ? "setup" : "plan"}.`,
          description: `Its plan is canceled and organizations are off.${kept ? ` ${kept}` : ""}${left}`,
          variant: "success",
        });
        onClose();
      } finally {
        refreshSetups(queryClient);
      }
    });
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
