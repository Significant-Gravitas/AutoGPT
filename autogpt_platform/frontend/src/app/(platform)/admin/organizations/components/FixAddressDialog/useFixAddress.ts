"use client";

import { usePostAdminMoveAWaitingCustomerSetup } from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure, isRefusal } from "../../failures";
import { useSending } from "../../useSending";
import { useStaffToast } from "../../useStaffToast";
import { useAddressCheck } from "../AddressCheck/useAddressCheck";
import { refreshSetups, toUnchangedTerms } from "../CustomerSetups/helpers";

export type OnMoved = (
  email: string,
  result: CustomerSetupResult,
  terms: ChangedCustomerSetup,
) => void;

interface Args {
  setup: PendingCustomerSetup;
  setups: PendingCustomerSetup[];
  onMoved: OnMoved;
}

// How the server's refusals begin that another name would settle
// (customer_setup_destination.py).
const NEEDS_A_NAME = /^This account (already )?owns /;

/** Moves a waiting setup to another address, in one step of the server: when
 * it refuses or asks back, nothing has changed. */
export function useFixAddress({ setup, setups, onMoved }: Args) {
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePostAdminMoveAWaitingCustomerSetup();
  const check = useAddressCheck(setups);
  const [error, setError] = useState<string | null>(null);
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  const [answers, setAnswers] = useState<Partial<ChangedCustomerSetup>>({});
  /** Null until the server refuses for want of another name. */
  const [name, setName] = useState<string | null>(null);

  function changeAddress(value: string) {
    check.change(value);
    setError(null);
    setChoice(null);
    setAnswers({});
    setName(null);
  }

  function handleFailure(moveError: unknown) {
    // An answer that was refused isn't sent again; whose account it is stays.
    setAnswers(({ confirmed_account_id }) =>
      confirmed_account_id ? { confirmed_account_id } : {},
    );
    if (isRefusal(moveError) && NEEDS_A_NAME.test(moveError.message)) {
      const own = setup.organization_id ? null : setup.organization_name;
      setName((typed) => typed ?? own ?? "");
    }
    setError(
      describeFailure(
        moveError,
        "No answer came, so it isn't known whether the setup was moved. Close this and look at the list before you try again.",
      ),
    );
  }

  function move(patch: Partial<ChangedCustomerSetup> = {}) {
    const email = check.checked;
    const terms = toUnchangedTerms(setup);
    if (!email || !terms || !check.isSettled) return;
    const given = {
      confirmed_account_id: check.account?.user.id ?? null,
      organization_name: name?.trim() || null,
      ...answers,
      ...patch,
    };
    setAnswers({ ...answers, ...patch });
    void send(async () => {
      setError(null);
      setChoice(null);
      try {
        const result = okData(
          await mutateAsync({ setupId: setup.id, data: { ...given, email } }),
        );
        if (!result) throw new Error("The move's answer has no result");
        if (result.choice) {
          setChoice(result.choice);
          return;
        }
        toast({ title: `Moved the setup to ${email}.`, variant: "success" });
        onMoved(email, result, { ...terms, organization_id: null, ...given });
      } catch (moveError) {
        handleFailure(moveError);
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return {
    check: { ...check, change: changeAddress },
    isSending,
    error,
    choice,
    name,
    changeName: (value: string) => {
      setName(value);
      setError(null);
    },
    isReady: check.isSettled && choice === null && name?.trim() !== "",
    move: () => move(),
    answer: (patch: Partial<ChangedCustomerSetup>) => move(patch),
  };
}
