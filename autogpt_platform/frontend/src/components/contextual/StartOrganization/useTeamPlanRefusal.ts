import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import type { FieldErrors } from "react-hook-form";

import {
  getGetV2GetPersonalOrganizationContextQueryKey,
  type getV2GetPersonalOrganizationContextResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";

import { creationError, type NewOrganizationValues } from "./helpers";

// The only trace left of what they tried.
const READING_TIME_MS = 15_000;

/**
 * Where the plan is on the page itself: read again, the page shows what became
 * of it. Why nothing was created stands under the name, also when that is
 * another one now, or in a message once the form is gone with its plan.
 */
export function useTeamPlanRefusal() {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [errors, setErrors] = useState<FieldErrors<NewOrganizationValues>>();

  async function handlePlanRefused(_name: string, error: unknown) {
    const queryKey = getGetV2GetPersonalOrganizationContextQueryKey();
    await queryClient.invalidateQueries({ queryKey });
    const answer =
      queryClient.getQueryData<getV2GetPersonalOrganizationContextResponse>(
        queryKey,
      );
    if (okData(answer)?.team_plan_waiting === false) {
      toast({
        title: creationError(error),
        variant: "destructive",
        duration: READING_TIME_MS,
      });
      return true;
    }
    showFailure(error);
    return true;
  }

  function showFailure(error: unknown) {
    setErrors({ name: { type: "server", message: creationError(error) } });
  }

  return { errors, handlePlanRefused, showFailure };
}
