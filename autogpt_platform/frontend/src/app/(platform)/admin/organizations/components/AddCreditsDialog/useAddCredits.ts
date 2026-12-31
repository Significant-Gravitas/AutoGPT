"use client";

import { usePostAdminAddCreditsToATeamOrganization } from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { okData } from "@/app/api/helpers";
import { useStaffToast } from "../../useStaffToast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { formatDollars, parseDollars } from "../../dollars";
import { describeFailure, isRefusal } from "../../failures";
import { refreshOrganizations } from "../../refresh";
import { useSending } from "../../useSending";

// How the server's refusals begin that say where the invoice's credits are
// (org_plan_admin.py): not here.
const IS_ABOUT_INVOICE = /^This payment reference (was|is) /;

interface Args {
  org: OrgPlanSummary;
  onClose: () => void;
}

/** Adds the credits an invoice paid for. The server adds them once for each
 * invoice, whatever is pressed, and nothing can take them back. */
export function useAddCredits({ org, onClose }: Args) {
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePostAdminAddCreditsToATeamOrganization();
  const [dollars, setDollars] = useState("");
  const [invoice, setInvoice] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // No answer came. The invoice and the amount stay as they were sent, as only
  // the same ones find out whether they were added without adding them twice.
  const [isUnknown, setIsUnknown] = useState(false);
  const credits = parseDollars(dollars);
  const reference = invoice.trim();
  const canAdd = credits !== null && reference !== "" && notice === null;

  function change(set: (value: string) => void, value: string) {
    set(value);
    setNotice(null);
    setError(null);
  }

  function add() {
    if (credits === null || !canAdd) return;
    void send(async () => {
      setError(null);
      try {
        const grant = okData(
          await mutateAsync({
            orgId: org.org_id,
            data: { amount: credits, reference },
          }),
        );
        if (!grant) throw new Error("The credits' answer has no result");
        setIsUnknown(false);
        if (!grant.granted) {
          setNotice(
            `Credits for ${grant.reference} were already added, so nothing changed. ${org.name} has ${formatDollars(grant.balance)}.`,
          );
          return;
        }
        toast({
          title: `Added ${formatDollars(credits)} to ${org.name}`,
          description: `${org.name} has ${formatDollars(grant.balance)} now.`,
          variant: "success",
        });
        onClose();
      } catch (addError) {
        const isRefused = isRefusal(addError);
        // Signed out, for one: that says nothing of the try before.
        const isSettled = isRefused && IS_ABOUT_INVOICE.test(addError.message);
        if (isRefused && (!isUnknown || isSettled)) {
          setIsUnknown(false);
          setError(describeFailure(addError, ""));
          return;
        }
        setIsUnknown(true);
        const unknown = `No answer came, so it isn't known whether the ${formatDollars(credits)} was added. Try again finds out: ${reference} adds its credits once, so nothing is added twice.`;
        setError(
          isRefused
            ? `${unknown} The last try was refused, which doesn't settle it: ${describeFailure(addError, "")}`
            : unknown,
        );
      } finally {
        refreshOrganizations(queryClient);
      }
    });
  }

  return {
    dollars,
    changeDollars: (value: string) => change(setDollars, value),
    invoice,
    changeInvoice: (value: string) => change(setInvoice, value),
    credits,
    canAdd,
    notice,
    error,
    isUnknown,
    isSending,
    add,
  };
}
