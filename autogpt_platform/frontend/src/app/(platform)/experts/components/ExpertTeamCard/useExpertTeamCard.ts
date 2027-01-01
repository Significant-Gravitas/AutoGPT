import { getListExpertsQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import {
  useHireExpert,
  useResumeExpertSchedules,
} from "@/services/experts/scoped-mutations";
import { Expert } from "@/app/api/__generated__/models/expert";
import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { HIRING_NEEDS_A_PLAN } from "@/services/experts/expert-limit";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

export function useExpertTeamCard(expert: Expert) {
  const expertId = expert.id;
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [isFireOpen, setIsFireOpen] = useState(false);
  const [isBudgetOpen, setIsBudgetOpen] = useState(false);
  const { mutate: resumeSchedules, isPending: isResuming } =
    useResumeExpertSchedules({
      mutation: {
        onSuccess: () => {
          queryClient.invalidateQueries({
            queryKey: getListExpertsQueryKey(),
          });
        },
        onError: () => {
          toast({
            title: "Could not resume schedules",
            description: "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  // Re-hiring the template is idempotent and restarts a failed setup.
  const { mutate: rehire, isPending: isRetryingSetup } = useHireExpert({
    mutation: {
      onSuccess: () => {
        queryClient.invalidateQueries({ queryKey: getListExpertsQueryKey() });
      },
      onError: (error) => {
        // Trying the setup again is a hire to the server, which needs a plan.
        if (
          toastIfPlanRequired(
            error,
            HIRING_NEEDS_A_PLAN,
            expert.organization_id,
          )
        )
          return;
        toast({ title: "Could not retry setup", variant: "destructive" });
      },
    },
  });

  function retrySetup() {
    if (!expert.source_template_id) return;
    rehire({ data: { template_id: expert.source_template_id } });
  }

  function handleResume() {
    resumeSchedules({ expertId });
  }

  function openFire() {
    setIsFireOpen(true);
  }

  function closeFire() {
    setIsFireOpen(false);
  }

  function openBudget() {
    setIsBudgetOpen(true);
  }

  function closeBudget() {
    setIsBudgetOpen(false);
  }

  return {
    handleResume,
    isResuming,
    retrySetup,
    isRetryingSetup,
    isFireOpen,
    openFire,
    closeFire,
    isBudgetOpen,
    openBudget,
    closeBudget,
  };
}
