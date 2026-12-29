"use client";

import { usePostAdminSetUpACustomer } from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure } from "../../failures";
import { useSending } from "../../useSending";
import {
  describeResult,
  EMPTY_FORM,
  refreshSetups,
  type SetupForm,
  toSetupTerms,
} from "./helpers";

export function useCustomerSetups(
  onSaved: (result: CustomerSetupResult) => void,
) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePostAdminSetUpACustomer();
  const [email, setEmail] = useState("");
  const [form, setForm] = useState(EMPTY_FORM);
  const [error, setError] = useState<string | null>(null);
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  // Kept beside the form, so that staff aren't asked again what they answered.
  const [answers, setAnswers] = useState<Partial<ChangedCustomerSetup>>({});
  const terms = toSetupTerms(form);
  const address = email.trim();

  function changeEmail(value: string) {
    setEmail(value);
    setAnswers({});
    setChoice(null);
    setError(null);
  }

  function update(patch: Partial<SetupForm>) {
    setForm((current) => ({ ...current, ...patch }));
    // Whose account it is stays true; where the plan goes may not.
    setAnswers(({ confirmed_account_id }) =>
      confirmed_account_id ? { confirmed_account_id } : {},
    );
    setChoice(null);
    setError(null);
  }

  function save(patch: Partial<ChangedCustomerSetup> = {}) {
    if (!terms || !address) return;
    const next = { ...answers, ...patch };
    setAnswers(next);
    void send(async () => {
      setError(null);
      try {
        const result = okData(
          await mutateAsync({ data: { ...terms, ...next, email: address } }),
        );
        if (!result) throw new Error("The setup's answer has no result");
        if (result.choice) {
          setChoice(result.choice);
          return;
        }
        toast({
          ...describeResult(result, {
            email: address,
            hasCredits: !!terms.credits,
          }),
          variant: "success",
        });
        onSaved(result);
      } catch (saveError) {
        setError(
          describeFailure(
            saveError,
            "No answer came, so it isn't known whether this was saved. Look for it in the list before you try again.",
          ),
        );
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return {
    email,
    setEmail: changeEmail,
    form,
    update,
    error,
    canSave: terms !== null && !!address && choice === null,
    isSaving: isSending,
    save: () => save(),
    choice,
    answer: save,
  };
}
