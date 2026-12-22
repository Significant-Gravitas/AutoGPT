"use client";

import {
  useGetAdminListWaitingCustomerSetups,
  usePostAdminSetUpACustomer,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { getErrorMessage } from "../../helpers";
import {
  describeResult,
  EMPTY_FORM,
  refreshSetups,
  type SetupForm,
  toSetupTerms,
} from "./helpers";

export function useCustomerSetups() {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [email, setEmail] = useState("");
  const [form, setForm] = useState(EMPTY_FORM);
  const [error, setError] = useState<string | null>(null);
  const setupsQuery = useGetAdminListWaitingCustomerSetups({
    query: { select: okData },
  });
  const saveMutation = usePostAdminSetUpACustomer();
  const terms = toSetupTerms(form);
  const address = email.trim();

  function update(patch: Partial<SetupForm>) {
    setForm((current) => ({ ...current, ...patch }));
  }

  async function save() {
    if (!terms || !address) return;
    setError(null);
    try {
      const result = okData(
        await saveMutation.mutateAsync({ data: { ...terms, email: address } }),
      );
      if (result) {
        toast({ ...describeResult(result, address), variant: "success" });
      }
    } catch (saveError) {
      setError(getErrorMessage(saveError));
      return;
    } finally {
      refreshSetups(queryClient);
    }
    setEmail("");
    setForm(EMPTY_FORM);
  }

  return {
    email,
    setEmail,
    form,
    update,
    error,
    canSave: terms !== null && !!address,
    isSaving: saveMutation.isPending,
    save,
    setups: setupsQuery.data ?? [],
    isLoading: setupsQuery.isLoading,
    isError: setupsQuery.isError,
    retry: () => void setupsQuery.refetch(),
  };
}
