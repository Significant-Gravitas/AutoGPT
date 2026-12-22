"use client";

import { usePutAdminChangeAWaitingCustomerSetup } from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { getErrorMessage } from "../../../../helpers";
import {
  describeResult,
  getSetupForm,
  refreshSetups,
  type SetupForm,
  toSetupTerms,
} from "../../helpers";

export function useChangeSetupDialog(setup: PendingCustomerSetup) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [isOpen, setIsOpen] = useState(false);
  const [form, setForm] = useState(() => getSetupForm(setup));
  const [error, setError] = useState<string | null>(null);
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  const changeMutation = usePutAdminChangeAWaitingCustomerSetup();
  const terms = toSetupTerms(form);

  function handleOpenChange(open: boolean) {
    setIsOpen(open);
    if (!open) return;
    setForm(getSetupForm(setup));
    setError(null);
    setChoice(null);
  }

  function update(patch: Partial<SetupForm>) {
    setForm((current) => ({ ...current, ...patch }));
    setChoice(null);
    setError(null);
  }

  async function save(chosen: Partial<ChangedCustomerSetup> = {}) {
    if (!terms) return;
    setError(null);
    try {
      const result = okData(
        await changeMutation.mutateAsync({
          setupId: setup.id,
          data: { ...terms, ...chosen },
        }),
      );
      setChoice(result?.choice ?? null);
      if (result?.choice) return;
      if (result) {
        toast({
          ...describeResult(result, setup.email, !!terms.credits),
          variant: "success",
        });
      }
    } catch (changeError) {
      setError(getErrorMessage(changeError));
      // A setup that isn't waiting any more leaves the list, and this dialog
      // and its error with it.
      if (changeError instanceof ApiError && changeError.status === 404) {
        toast({
          title: "Couldn't change the setup",
          description: getErrorMessage(changeError),
          variant: "destructive",
        });
      }
      refreshSetups(queryClient);
      return;
    }
    setIsOpen(false);
    refreshSetups(queryClient);
  }

  return {
    isOpen,
    handleOpenChange,
    close: () => setIsOpen(false),
    form,
    update,
    error,
    canSave: terms !== null,
    isSaving: changeMutation.isPending,
    save: () => save(),
    choice,
    saveFor: (name: string) => void save({ organization_name: name }),
    saveAnother: () => void save({ create_another: true }),
  };
}
