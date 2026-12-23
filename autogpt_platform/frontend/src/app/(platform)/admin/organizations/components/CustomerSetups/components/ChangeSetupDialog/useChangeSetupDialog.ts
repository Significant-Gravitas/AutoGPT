"use client";

import { usePutAdminChangeAWaitingCustomerSetup } from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { getErrorMessage } from "../../../../helpers";
import {
  describeResult,
  getSetupForm,
  refreshSetups,
  type SetupForm,
  toChosen,
  toNew,
  toSetupTerms,
} from "../../helpers";

export function useChangeSetupDialog(setup: PendingCustomerSetup) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [isOpen, setIsOpen] = useState(false);
  const [form, setForm] = useState(() => getSetupForm(setup));
  const [error, setError] = useState<string | null>(null);
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  // Counts the edits, so an answer to an older form doesn't change this one.
  const edits = useRef(0);
  const changeMutation = usePutAdminChangeAWaitingCustomerSetup();
  const terms = toSetupTerms(form);

  function handleOpenChange(open: boolean) {
    setIsOpen(open);
    edits.current += 1;
    if (!open) return;
    setForm(getSetupForm(setup));
    setError(null);
    setChoice(null);
  }

  function update(patch: Partial<SetupForm>) {
    edits.current += 1;
    setForm((current) => ({ ...current, ...patch }));
    setChoice(null);
    setError(null);
  }

  async function save(chosen: Partial<ChangedCustomerSetup> = {}) {
    if (!terms) return;
    const saved = edits.current;
    setError(null);
    try {
      const result = okData(
        await changeMutation.mutateAsync({
          setupId: setup.id,
          data: { ...terms, ...chosen },
        }),
      );
      if (result?.choice) {
        if (saved === edits.current) setChoice(result.choice);
        return;
      }
      if (result) {
        toast({
          ...describeResult(result, {
            email: setup.email,
            hasCredits: !!terms.credits,
            hasNewerEdits: saved !== edits.current,
          }),
          variant: "success",
        });
      }
    } catch (changeError) {
      if (saved === edits.current) setError(getErrorMessage(changeError));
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
    if (saved === edits.current) setIsOpen(false);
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
    // Kept in the form, so the admin isn't asked again for the same email.
    confirmAccount: (accountID: string) => {
      setForm((current) => ({ ...current, confirmedAccountID: accountID }));
      void save({ confirmed_account_id: accountID });
    },
    saveFor: (organization: OrganizationOption) =>
      void save(toChosen(organization)),
    saveAnother: (name: string) => void save(toNew(name)),
  };
}
