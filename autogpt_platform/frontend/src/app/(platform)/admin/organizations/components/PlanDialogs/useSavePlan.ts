"use client";

import { usePutAdminSetATeamOrganizationSPlan } from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanInput } from "@/app/api/__generated__/models/orgPlanInput";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure } from "../../failures";
import { refreshOrganizations } from "../../refresh";
import { useSending } from "../../useSending";

interface Args {
  org: OrgPlanSummary;
  onClose: () => void;
}

export function useSavePlan({ org, onClose }: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePutAdminSetATeamOrganizationSPlan();
  const [error, setError] = useState<string | null>(null);

  function save(plan: OrgPlanInput, saved: string, detail?: string) {
    void send(async () => {
      setError(null);
      try {
        await mutateAsync({ orgId: org.org_id, data: plan });
        toast({ title: saved, description: detail, variant: "success" });
        onClose();
      } catch (saveError) {
        setError(
          describeFailure(
            saveError,
            "No answer came, so it isn't known whether this was saved. Now shows the plan as it is once it loads again.",
          ),
        );
      } finally {
        refreshOrganizations(queryClient);
      }
    });
  }

  return { isSending, error, save, clearError: () => setError(null) };
}
