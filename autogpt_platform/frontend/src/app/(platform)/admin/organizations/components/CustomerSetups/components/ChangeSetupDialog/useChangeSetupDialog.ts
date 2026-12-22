"use client";

import { usePutAdminChangeAWaitingCustomerSetup } from "@/app/api/__generated__/endpoints/admin/admin";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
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
  const changeMutation = usePutAdminChangeAWaitingCustomerSetup();
  const terms = toSetupTerms(form);

  function handleOpenChange(open: boolean) {
    setIsOpen(open);
    if (!open) return;
    setForm(getSetupForm(setup));
    setError(null);
  }

  function update(patch: Partial<SetupForm>) {
    setForm((current) => ({ ...current, ...patch }));
  }

  async function save() {
    if (!terms) return;
    setError(null);
    try {
      const result = okData(
        await changeMutation.mutateAsync({ setupId: setup.id, data: terms }),
      );
      if (result) {
        toast({ ...describeResult(result, setup.email), variant: "success" });
      }
    } catch (changeError) {
      setError(getErrorMessage(changeError));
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
    save,
  };
}
