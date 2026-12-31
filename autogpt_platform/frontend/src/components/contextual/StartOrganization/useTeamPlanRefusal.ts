import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import type { FieldErrors } from "react-hook-form";

import {
  getGetV2GetPersonalOrganizationContextQueryKey,
  type getV2GetPersonalOrganizationContextResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";

import {
  creationError,
  type NewOrganizationValues,
  planKey,
  toWaitingPlan,
  type WaitingPlan,
} from "./helpers";

// The only trace left of what they tried.
const READING_TIME_MS = 15_000;

interface Refusal {
  /** The plan the page showed right after it, which may be another one. */
  shownWith: string | null;
  errors: FieldErrors<NewOrganizationValues>;
}

/**
 * Where the plan is on the page itself: read again, the page shows what became
 * of it. Why nothing was created stands under the name, also when that is
 * another one now, or in a message once the form is gone with its plan. It goes
 * with the plan it was said beside.
 */
export function useTeamPlanRefusal(plan: WaitingPlan) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [refusal, setRefusal] = useState<Refusal | null>(null);
  // What the page shows by the time the server refuses, not what it showed as
  // the form was sent.
  const latest = useRef(plan);
  useEffect(() => {
    latest.current = plan;
  }, [plan]);

  const queryKey = getGetV2GetPersonalOrganizationContextQueryKey();
  function readContext() {
    return okData(
      queryClient.getQueryData<getV2GetPersonalOrganizationContextResponse>(
        queryKey,
      ),
    );
  }

  /** Always explained: here the person sees no plan but this one. */
  async function handlePlanRefused(_name: string, error: unknown) {
    await queryClient.invalidateQueries({ queryKey });
    if (readContext()?.team_plan_waiting !== false) {
      showFailure(error);
      return true;
    }
    toast({
      title: creationError(error),
      variant: "destructive",
      duration: READING_TIME_MS,
    });
    return true;
  }

  function showFailure(error: unknown) {
    const context = readContext();
    const now = context?.team_plan_waiting
      ? toWaitingPlan(context)
      : latest.current;
    setRefusal({
      shownWith: planKey(now),
      errors: { name: { type: "server", message: creationError(error) } },
    });
  }

  return {
    errors:
      refusal && refusal.shownWith === planKey(plan)
        ? refusal.errors
        : undefined,
    handlePlanRefused,
    showFailure,
  };
}
