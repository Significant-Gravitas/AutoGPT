"use client";

import {
  useDeleteAdminCancelAWaitingCustomerSetup,
  usePostAdminSetUpACustomer,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure } from "../../failures";
import { useSending } from "../../useSending";
import { useAddressCheck } from "../AddressCheck/useAddressCheck";
import { refreshSetups } from "../../refresh";
import { toUnchangedTerms } from "../CustomerSetups/helpers";
import { describeLost, hasEnded } from "./helpers";
import { useNewPlace } from "./useNewPlace";

interface Args {
  setup: PendingCustomerSetup;
  setups: PendingCustomerSetup[];
  onSaved: (
    email: string,
    result: CustomerSetupResult,
    terms: ChangedCustomerSetup,
  ) => void;
}

/** Moves a waiting setup to another address. The server has no such step, so
 * the old one is canceled and the same terms are saved for the new address,
 * in that order: an invoice that a waiting setup holds is refused. */
export function useFixAddress({ setup, setups, onSaved }: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const cancelMutation = useDeleteAdminCancelAWaitingCustomerSetup();
  const saveMutation = usePostAdminSetUpACustomer();
  const [isCanceled, setIsCanceled] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  const [answers, setAnswers] = useState<Partial<ChangedCustomerSetup>>({});
  // The old one leaves the list once it is canceled, and nothing waits for it.
  const check = useAddressCheck(
    isCanceled ? setups.filter((other) => other.id !== setup.id) : setups,
  );
  const place = useNewPlace(setup, check.isSettled ? check.account : null);
  const terms = toUnchangedTerms(setup);

  function changeAddress(value: string) {
    check.change(value);
    place.reset();
    setChoice(null);
    setAnswers({});
    setError(null);
  }

  async function cancelOld() {
    try {
      await cancelMutation.mutateAsync({ setupId: setup.id });
      setIsCanceled(true);
      return true;
    } catch (cancelError) {
      setError(
        describeFailure(
          cancelError,
          "No answer came, so it isn't known whether the setup was canceled. Nothing was saved for the new address. Close this and look at the list.",
        ),
      );
      return false;
    }
  }

  async function saveNew(email: string, patch: Partial<ChangedCustomerSetup>) {
    if (!terms) return;
    try {
      const newTerms = {
        ...terms,
        // It was one of the old account's.
        organization_id: null,
        confirmed_account_id: check.account?.user.id ?? null,
        ...place.terms,
        ...patch,
      };
      const result = okData(
        await saveMutation.mutateAsync({ data: { ...newTerms, email } }),
      );
      if (!result) throw new Error("The setup's answer has no result");
      if (result.choice) {
        setChoice(result.choice);
        return;
      }
      toast({ title: `Moved the setup to ${email}.`, variant: "success" });
      onSaved(email, result, newTerms);
    } catch (saveError) {
      setError(describeLost(setup.email, describeFailure(saveError, "")));
    }
  }

  function move(patch: Partial<ChangedCustomerSetup> = {}) {
    const email = check.checked;
    if (!email || !check.isSettled || !place.isSettled) return;
    // The server refuses to save such terms, and would do so only once the old
    // setup is canceled.
    if (hasEnded(setup)) {
      setError("The plan's last day has already passed");
      return;
    }
    const nextAnswers = { ...answers, ...patch };
    setAnswers(nextAnswers);
    void send(async () => {
      setError(null);
      setChoice(null);
      try {
        if (isCanceled || (await cancelOld())) {
          await saveNew(email, nextAnswers);
        }
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return {
    check: { ...check, change: changeAddress },
    place,
    isCanceled,
    isSending,
    error,
    choice,
    move: () => move(),
    answer: (patch: Partial<ChangedCustomerSetup>) => move(patch),
  };
}
