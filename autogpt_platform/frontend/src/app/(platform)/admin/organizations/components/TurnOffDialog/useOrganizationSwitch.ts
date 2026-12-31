"use client";

import {
  useDeleteAdminDisableATeamOrganizationSAccess,
  usePutAdminEnableATeamOrganizationSAccess,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { useStaffToast } from "../../useStaffToast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure } from "../../failures";
import { refreshOrganizations } from "../../refresh";
import { useSending } from "../../useSending";

/** Turns organizations on or off for one organization, whoever owns it. */
export function useOrganizationSwitch(
  org: Pick<OrgPlanSummary, "org_id" | "name">,
) {
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const onMutation = usePutAdminEnableATeamOrganizationSAccess();
  const offMutation = useDeleteAdminDisableATeamOrganizationSAccess();
  const [error, setError] = useState<string | null>(null);

  function turn(on: boolean, onDone?: () => void) {
    const word = on ? "on" : "off";
    void send(async () => {
      setError(null);
      try {
        if (on) {
          await onMutation.mutateAsync({
            orgId: org.org_id,
            data: { note: null },
          });
        } else {
          await offMutation.mutateAsync({ orgId: org.org_id });
        }
        toast({
          title: `Organizations are ${word} for ${org.name}`,
          variant: "success",
        });
        onDone?.();
      } catch (turnError) {
        setError(
          describeFailure(
            turnError,
            `No answer came, so it isn't known whether organizations are ${word} for ${org.name}. Its record shows it once it loads again.`,
          ),
        );
      } finally {
        refreshOrganizations(queryClient);
      }
    });
  }

  return { isSending, error, turn, forgetError: () => setError(null) };
}
