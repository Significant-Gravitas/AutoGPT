"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import { useStaffToast } from "../../useStaffToast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { formatDollars } from "../../dollars";
import { refreshSetups } from "../../refresh";
import { useSending } from "../../useSending";
import { AccountStandsNow, LINK_MESSAGE_MS } from "../AccountStandsNow";
import { possessive } from "../CustomerSetups/names";
import { useTakeBackSteps } from "./useTakeBackSteps";

interface Args {
  org: OrgPlanSummary;
  plan: OrgPlanView;
  onClose: () => void;
}

/** Undoes a setup that reached the wrong account, a step at a time. Doing a
 * step twice changes nothing, so a try after a failure does them all again. */
export function useTakeBack({ org, plan, onClose }: Args) {
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const [error, setError] = useState<string | null>(null);
  const { runSteps } = useTakeBackSteps({ org, plan });

  function takeBack() {
    void send(async () => {
      setError(null);
      try {
        const result = await runSteps();
        if ("failed" in result) {
          setError(result.failed);
          return;
        }
        const left =
          org.balance > 0
            ? ` ${formatDollars(org.balance)} of credits are still in its balance.`
            : "";
        const { text, accountID } = result.done;
        toast({
          title: `Took back ${possessive(org.name)} ${org.from_setup ? "setup" : "plan"}.`,
          description: accountID ? (
            <>
              {`Its plan is canceled. ${text} `}
              <AccountStandsNow userID={accountID} />
              {left}
            </>
          ) : (
            `Its plan is canceled. ${text}${left}`
          ),
          duration: accountID ? LINK_MESSAGE_MS : undefined,
          variant: "success",
        });
        onClose();
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return { error, isSending, takeBack };
}
