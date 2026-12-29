"use client";

import { usePutAdminChangeAWaitingCustomerSetup } from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure } from "../../failures";
import { useSending } from "../../useSending";
import { describeResult, refreshSetups } from "../CustomerSetups/helpers";

interface Args {
  setup: PendingCustomerSetup;
  onSaved: () => void;
}

interface Question {
  choice: SetupChoice;
  /** What was being saved when the server asked back. */
  terms: ChangedCustomerSetup;
}

/** Saves a waiting setup again. The server can ask back instead of saving, on
 * any save; the answer goes with the same terms. */
export function useSaveSetup({ setup, onSaved }: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePutAdminChangeAWaitingCustomerSetup();
  const [question, setQuestion] = useState<Question | null>(null);
  const [error, setError] = useState<string | null>(null);

  function save(terms: ChangedCustomerSetup) {
    return send(async () => {
      setError(null);
      try {
        const result = okData(
          await mutateAsync({ setupId: setup.id, data: terms }),
        );
        if (!result) throw new Error("The setup's answer has no result");
        if (result.choice) {
          setQuestion({ choice: result.choice, terms });
          return;
        }
        toast({
          ...describeResult(result, {
            email: setup.email,
            hasCredits: !!terms.credits,
          }),
          variant: "success",
        });
        onSaved();
      } catch (saveError) {
        setError(
          describeFailure(
            saveError,
            "No answer came, so it isn't known whether this was saved. Close this and look at the list before you try again.",
          ),
        );
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return {
    isSending,
    error,
    save: (terms: ChangedCustomerSetup) => void save(terms),
    choice: question?.choice ?? null,
    answer: (patch: Partial<ChangedCustomerSetup>) => {
      if (question) void save({ ...question.terms, ...patch });
    },
    /** What was asked or refused is about terms that have changed since. */
    reset: () => {
      setQuestion(null);
      setError(null);
    },
  };
}
