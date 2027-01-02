"use client";

import { usePostAdminSetUpACustomer } from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure, getRefusalCode } from "../../failures";
import { useSending } from "../../useSending";
import {
  type CheckedAccount,
  getOwnedWithoutPlan,
} from "../AddressCheck/checkAddress";
import { useAddressCheck } from "../AddressCheck/useAddressCheck";
import {
  EMPTY_FORM,
  type SetupForm,
  toSetupTerms,
} from "../CustomerSetups/form";
import { refreshSetups } from "../../refresh";
import type { Destination } from "../SetupFixes/destination";
import { placeRefusal, type Step } from "./refusals";

interface Args {
  setups: PendingCustomerSetup[];
  initialEmail?: string;
  onSaved: (
    email: string,
    result: CustomerSetupResult,
    terms: ChangedCustomerSetup,
  ) => void;
}

export function useSetUpCustomer({ setups, initialEmail, onSaved }: Args) {
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePostAdminSetUpACustomer();
  const check = useAddressCheck(setups, initialEmail);
  const [step, setStep] = useState<Step>("buyer");
  const [hasMoved, setHasMoved] = useState(false);
  const [form, setForm] = useState(EMPTY_FORM);
  const [isNewOne, setIsNewOne] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [focus, setFocus] = useState<"invoice" | "last-day" | null>(null);
  // What the server said when it asked back instead of saving.
  const [serverAccount, setServerAccount] = useState<ExistingAccount | null>(
    null,
  );
  const [isServerAccountTheirs, setIsServerAccountTheirs] = useState(false);
  const [serverChoices, setServerChoices] = useState<OrganizationOption[]>();
  // The server saw an account that the check may not see, so its word counts.
  const isBuyerSettled = serverAccount
    ? isServerAccountTheirs && !check.waiting
    : check.isSettled;
  // What the check found is about another account when the server names one.
  const account =
    !serverAccount || serverAccount.id === check.account?.user.id
      ? check.account
      : null;
  const theirs = serverChoices ?? getChoices(account);
  const destination = getDestination(form, isNewOne);
  // With theirs there, a setup that names none of them, or a new one without a
  // name, could go on one that staff didn't mean.
  const isUndecided =
    theirs.length > 0 &&
    (!destination || (destination.kind === "new" && !destination.name.trim()));
  const terms = isUndecided ? null : toSetupTerms(form);

  function goTo(next: Step) {
    setStep(next);
    setHasMoved(true);
    setError(null);
    setFocus(null);
  }

  // What was said and chosen is about the account that had the address before.
  function forgetAccount() {
    setError(null);
    setServerAccount(null);
    setIsServerAccountTheirs(false);
    setServerChoices(undefined);
    setForm((current) => ({ ...current, organization: null }));
    setIsNewOne(false);
  }

  function changeAddress(value: string) {
    check.change(value);
    forgetAccount();
  }

  function checkAgain() {
    check.check();
    forgetAccount();
  }

  function update(patch: Partial<SetupForm>) {
    setForm((current) => ({ ...current, ...patch }));
    setError(null);
  }

  function choose(next: Destination) {
    setIsNewOne(next.kind === "new");
    if (next.kind === "theirs") {
      update({ organization: next.organization });
      return;
    }
    // Choosing a new one keeps the name that was typed before.
    update({
      organization: null,
      organizationName: isNewOne ? next.name : form.organizationName,
    });
  }

  function answer(choice: SetupChoice) {
    if (choice.account) {
      forgetAccount();
      setServerAccount(choice.account);
      goTo("buyer");
      return;
    }
    setServerChoices(choice.without_plan ?? []);
    setForm((current) => ({ ...current, organization: null }));
    setIsNewOne(false);
    goTo("plan");
  }

  function refuse(saveError: unknown) {
    const place = placeRefusal(getRefusalCode(saveError));
    if (place.isCheckedAgain) checkAgain();
    setStep(place.step);
    setFocus(place.field ?? null);
    setError(
      describeFailure(
        saveError,
        "No answer came, so it isn't known whether this was saved. Look for it in the list before you try again.",
      ),
    );
  }

  function save() {
    const email = check.checked;
    if (!terms || !email || !isBuyerSettled) return;
    void send(async () => {
      setError(null);
      const sent = {
        ...terms,
        confirmed_account_id:
          serverAccount?.id ?? check.account?.user.id ?? null,
        // Staff saw theirs and chose a new one.
        create_another: theirs.length > 0 && !terms.organization_id,
      };
      try {
        const result = okData(await mutateAsync({ data: { ...sent, email } }));
        if (!result) throw new Error("The setup's answer has no result");
        if (result.choice) answer(result.choice);
        else onSaved(email, result, sent);
      } catch (saveError) {
        refuse(saveError);
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return {
    check: { ...check, change: changeAddress, check: checkAgain },
    /** What the check found, unless the server names another account. */
    account,
    serverAccount,
    isBuyerSettled,
    confirmServerAccount: () => {
      setIsServerAccountTheirs(true);
      goTo(terms ? "review" : "plan");
    },
    step,
    hasMoved,
    goTo,
    form,
    update,
    theirs,
    destination,
    choose,
    canReview: terms !== null,
    // A sentence about a field shows under it.
    error: focus ? null : error,
    refusal: focus && error ? { field: focus, message: error } : null,
    isSending,
    save,
  };
}

export type SetUpCustomerState = ReturnType<typeof useSetUpCustomer>;

// An account that hasn't shown the address is theirs isn't asked about: its
// organizations may have nothing to do with the customer.
function getChoices(account: CheckedAccount | null): OrganizationOption[] {
  if (!account?.user.emailVerified) return [];
  return getOwnedWithoutPlan(account).map((org) => ({
    id: org.org_id,
    name: org.name,
  }));
}

function getDestination(
  form: SetupForm,
  isNewOne: boolean,
): Destination | null {
  if (form.organization) {
    return { kind: "theirs", organization: form.organization };
  }
  return isNewOne ? { kind: "new", name: form.organizationName } : null;
}
