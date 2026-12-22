"use client";

import {
  useGetAdminListWaitingCustomerSetups,
  usePostAdminSetUpACustomer,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { getErrorMessage, PAGE_SIZE, pageCount } from "../../helpers";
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
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  const [page, setPage] = useState(1);
  const setupsQuery = useGetAdminListWaitingCustomerSetups(
    { page, page_size: PAGE_SIZE },
    { query: { select: okData } },
  );
  const total = setupsQuery.data?.total ?? 0;
  const pages = pageCount(total, PAGE_SIZE);
  // The last setup of the last page was canceled or applied.
  if (setupsQuery.data && page > pages) setPage(pages);
  const saveMutation = usePostAdminSetUpACustomer();
  const terms = toSetupTerms(form);
  const address = email.trim();

  function changeEmail(value: string) {
    setEmail(value);
    setChoice(null);
    setError(null);
  }

  function update(patch: Partial<SetupForm>) {
    setForm((current) => ({ ...current, ...patch }));
    setChoice(null);
    setError(null);
  }

  async function save(chosen: Partial<ChangedCustomerSetup> = {}) {
    if (!terms || !address) return;
    setError(null);
    try {
      const result = okData(
        await saveMutation.mutateAsync({
          data: { ...terms, ...chosen, email: address },
        }),
      );
      setChoice(result?.choice ?? null);
      if (result?.choice) return;
      if (result) {
        toast({
          ...describeResult(result, address, !!terms.credits),
          variant: "success",
        });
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
    setEmail: changeEmail,
    form,
    update,
    error,
    canSave: terms !== null && !!address,
    isSaving: saveMutation.isPending,
    save: () => save(),
    choice,
    saveFor: (name: string) => void save({ organization_name: name }),
    saveAnother: () => void save({ create_another: true }),
    setups: setupsQuery.data?.setups ?? [],
    page,
    pages,
    setPage,
    isLoading: setupsQuery.isLoading,
    isError: setupsQuery.isError,
    retry: () => void setupsQuery.refetch(),
  };
}
