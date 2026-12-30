"use client";

import { usePostAdminMoveAWaitingCustomerSetup } from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { okData } from "@/app/api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure, isRefusal } from "../../failures";
import { refreshSetups } from "../../refresh";
import { useSending } from "../../useSending";
import { useStaffToast } from "../../useStaffToast";
import { useAddressCheck } from "../AddressCheck/useAddressCheck";
import { toUnchangedTerms } from "../CustomerSetups/helpers";
import {
  type Destination,
  toDestinationTerms,
} from "../SetupFixes/destination";
import { hasEnded, REFUSALS } from "./helpers";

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

/** Moves a waiting setup to another address, in one step of the server: when
 * it refuses or asks back, nothing has changed. */
export function useFixAddress({ setup, setups, onMoved }: Args) {
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePostAdminMoveAWaitingCustomerSetup();
  // Itself under the new address, once a move whose answer was lost is there.
  const check = useAddressCheck(setups.filter(({ id }) => id !== setup.id));
  const [error, setError] = useState<string | null>(null);
  const [isTooLate, setIsTooLate] = useState(hasEnded(setup));
  const [isUnanswered, setIsUnanswered] = useState(false);
  /** Whom the server asks about, when the check didn't see that account. */
  const [askedAbout, setAskedAbout] = useState<ExistingAccount | null>(null);
  const [confirmedID, setConfirmedID] = useState<string | null>(null);
  /** What the server asks to choose among. */
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  const [destination, setDestination] = useState<Destination | null>(null);
  /** Null until the server refuses for want of another name. */
  const [name, setName] = useState<string | null>(null);
  const isChosen = destination?.kind === "theirs" || !!destination?.name.trim();

  function changeAddress(value: string) {
    check.change(value);
    setError(null);
    setAskedAbout(null);
    setConfirmedID(null);
    setChoice(null);
    setDestination(null);
    setName(null);
  }

  function choose(next: Destination) {
    const isFirstNew = next.kind === "new" && destination?.kind !== "new";
    setDestination(
      isFirstNew ? { kind: "new", name: choice?.named ?? "" } : next,
    );
    setError(null);
  }

  function ask(asked: SetupChoice) {
    setAskedAbout(asked.account ?? null);
    setChoice(asked.account ? null : asked);
    setDestination(null);
  }

  function finish(email: string, result: CustomerSetupResult, given: object) {
    const terms = toUnchangedTerms(setup);
    if (!terms) return;
    toast({ title: `Moved the setup to ${email}.`, variant: "success" });
    onMoved(email, result, { ...terms, organization_id: null, ...given });
  }

  function handleFailure(moveError: unknown, email: string) {
    // What was chosen may be what is refused, so the next try asks again.
    setChoice(null);
    setDestination(null);
    if (!isRefusal(moveError)) {
      setIsUnanswered(true);
      setError(
        "No answer came, so it isn't known whether the setup was moved. Try again finds out: a setup that has moved isn't moved twice.",
      );
      return;
    }
    const { message } = moveError;
    const moved = setups.find(({ id }) => id === setup.id);
    if (
      isUnanswered &&
      REFUSALS.isThereAlready.test(message) &&
      moved?.email === email
    ) {
      finish(email, { pending: moved }, {});
      return;
    }
    setIsUnanswered(false);
    if (REFUSALS.hasEnded.test(message)) {
      setIsTooLate(true);
      return;
    }
    if (REFUSALS.needsAName.test(message)) {
      const own = setup.organization_id ? null : setup.organization_name;
      setName((typed) => typed ?? own ?? "");
    }
    setError(describeFailure(moveError, ""));
  }

  function move(accountID = confirmedID) {
    const email = check.checked;
    if (!email || !check.isSettled) return;
    const given = {
      confirmed_account_id: accountID ?? check.account?.user.id ?? null,
      ...(destination
        ? toDestinationTerms(destination)
        : { organization_name: name?.trim() || null }),
    };
    void send(async () => {
      setError(null);
      setAskedAbout(null);
      try {
        const result = okData(
          await mutateAsync({ setupId: setup.id, data: { ...given, email } }),
        );
        if (!result) throw new Error("The move's answer has no result");
        setIsUnanswered(false);
        if (result.choice) ask(result.choice);
        else finish(email, result, given);
      } catch (moveError) {
        handleFailure(moveError, email);
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  return {
    check: { ...check, change: changeAddress },
    isSending,
    error,
    isTooLate,
    /** Nothing is promised to stay as it is once a move may have happened. */
    isTriedAlready: error !== null || isUnanswered,
    askedAbout,
    confirm: (accountID: string) => {
      setConfirmedID(accountID);
      move(accountID);
    },
    choice,
    destination,
    choose,
    name,
    changeName: (value: string) => {
      setName(value);
      setError(null);
    },
    isReady:
      check.isSettled &&
      askedAbout === null &&
      (choice === null || isChosen) &&
      name?.trim() !== "",
    move: () => move(),
  };
}
