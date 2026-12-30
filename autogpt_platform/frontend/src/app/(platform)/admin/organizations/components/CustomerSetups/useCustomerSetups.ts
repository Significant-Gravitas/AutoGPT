"use client";

import {
  useGetAdminListWaitingCustomerSetups,
  usePostAdminSetUpACustomer,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { getErrorMessage, PAGE_SIZE, pageCount } from "../../helpers";
import {
  describeResult,
  EMPTY_FORM,
  refreshSetups,
  type SetupForm,
  toChosen,
  toNew,
  toSetupTerms,
} from "./helpers";

export function useCustomerSetups() {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [email, setEmail] = useState("");
  const [form, setForm] = useState(EMPTY_FORM);
  const [error, setError] = useState<string | null>(null);
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  // Counts the edits, so an answer to an older form doesn't change this one.
  const edits = useRef(0);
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
    edits.current += 1;
    setEmail(value);
    setForm((current) => ({ ...current, confirmedAccountID: null }));
    setChoice(null);
    setError(null);
  }

  function update(patch: Partial<SetupForm>) {
    edits.current += 1;
    setForm((current) => ({ ...current, ...patch }));
    setChoice(null);
    setError(null);
  }

  async function save(chosen: Partial<ChangedCustomerSetup> = {}) {
    if (!terms || !address) return;
    const saved = edits.current;
    setError(null);
    try {
      const result = okData(
        await saveMutation.mutateAsync({
          data: { ...terms, ...chosen, email: address },
        }),
      );
      if (result?.choice) {
        if (saved === edits.current) setChoice(result.choice);
        return;
      }
      setChoice(null);
      if (result) {
        toast({
          ...describeResult(result, {
            email: address,
            hasCredits: !!terms.credits,
            hasNewerEdits: saved !== edits.current,
          }),
          variant: "success",
        });
      }
    } catch (saveError) {
      if (saved === edits.current) setError(getErrorMessage(saveError));
      return;
    } finally {
      refreshSetups(queryClient);
    }
    if (saved !== edits.current) return;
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
    // Kept in the form, so the admin isn't asked again for the same email.
    confirmAccount: (accountID: string) => {
      setForm((current) => ({ ...current, confirmedAccountID: accountID }));
      void save({ confirmed_account_id: accountID });
    },
    saveFor: (organization: OrganizationOption) =>
      void save(toChosen(organization)),
    saveAnother: (name: string) => void save(toNew(name)),
    setups: setupsQuery.data?.setups ?? [],
    page,
    pages,
    setPage,
    isLoading: setupsQuery.isLoading,
    isError: setupsQuery.isError,
    retry: () => void setupsQuery.refetch(),
  };
}
