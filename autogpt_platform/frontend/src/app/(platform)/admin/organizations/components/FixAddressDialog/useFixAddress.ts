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
import { describeFailure, getRefusalCode, isRefusal } from "../../failures";
import { refreshSetups } from "../../refresh";
import { useSending } from "../../useSending";
import { useStaffToast } from "../../useStaffToast";
import { normalizeAddress } from "../AddressCheck/checkAddress";
import { useAddressCheck } from "../AddressCheck/useAddressCheck";
import { toUnchangedTerms } from "../CustomerSetups/helpers";
import {
  type Destination,
  toDestinationTerms,
} from "../SetupFixes/destination";
import {
  describeGone,
  describeUnknownPlan,
  hasEnded,
  LAST_DAY_PASSED,
  needsAName,
  type Stop,
} from "./helpers";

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
export function useFixAddress({ setup: opened, setups, onMoved }: Args) {
  // Somebody else may have changed or moved it since the dialog opened.
  const setup = setups.find(({ id }) => id === opened.id) ?? opened;
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePostAdminMoveAWaitingCustomerSetup();
  // Itself under the new address, once a move whose answer was lost is there.
  const check = useAddressCheck(setups.filter(({ id }) => id !== setup.id));
  const [error, setError] = useState<string | null>(null);
  const [stop, setStop] = useState<Stop | null>(() =>
    hasEnded(setup) ? LAST_DAY_PASSED : null,
  );
  /** The addresses of moves whose answer never came, the latest last: the
   * setup may be at any of them, also once another address is typed. */
  const [unanswered, setUnanswered] = useState<string[]>([]);
  /** Whom the server asks about, when the check didn't see that account. */
  const [askedAbout, setAskedAbout] = useState<ExistingAccount | null>(null);
  const [confirmedID, setConfirmedID] = useState<string | null>(null);
  /** What the server asks to choose among. */
  const [choice, setChoice] = useState<SetupChoice | null>(null);
  const [destination, setDestination] = useState<Destination | null>(null);
  /** Null until the server refuses for want of another name. */
  const [name, setName] = useState<string | null>(null);
  const [refusedName, setRefusedName] = useState("");
  // Once a move may have been made, back to this one can be what staff want.
  const isThereAlready =
    unanswered.length === 0 && check.checked === normalizeAddress(setup.email);
  const isNameAccepted =
    name === null || (name.trim() !== "" && !isSameName(name, refusedName));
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

  function finish(
    email: string,
    result: CustomerSetupResult,
    given: Partial<ChangedCustomerSetup>,
  ) {
    const terms = toUnchangedTerms(setup);
    toast({ title: `Moved the setup to ${email}.`, variant: "success" });
    if (!terms) {
      setStop(describeUnknownPlan(email));
      return;
    }
    onMoved(email, result, { ...terms, organization_id: null, ...given });
  }

  function handleFailure(
    moveError: unknown,
    email: string,
    sentName: string | null,
  ) {
    // What was chosen may be what is refused, so the next try asks again.
    setChoice(null);
    setDestination(null);
    if (!isRefusal(moveError)) {
      setUnanswered([...unanswered.filter((one) => one !== email), email]);
      setError(
        "No answer came, so it isn't known whether the setup was moved. Try again finds out: a setup that has moved isn't moved twice.",
      );
      return;
    }
    const code = getRefusalCode(moveError);
    if (unanswered.includes(email) && code === "setup_has_that_address") {
      // The list may not be loaded again yet. The receipt follows it then.
      finish(email, { pending: { ...setup, email } }, {});
      return;
    }
    if (code === "setup_gone") {
      setStop(
        unanswered.length > 0
          ? describeGone(setup, unanswered)
          : { why: moveError.message },
      );
      return;
    }
    // That says nothing of a try before that wasn't answered.
    if (code === "last_day_passed") {
      setStop(LAST_DAY_PASSED);
      return;
    }
    if (needsAName(code)) {
      // With none sent, the server goes by the setup's own.
      const own = setup.organization_id ? null : setup.organization_name;
      setRefusedName(sentName ?? own ?? "");
      setName(sentName ?? own ?? "");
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
        if (!result.choice) {
          setUnanswered([]);
          finish(email, result, given);
          return;
        }
        // It asks only about an address that the setup isn't at. That says
        // nothing of a move to another one.
        setUnanswered(unanswered.filter((one) => one !== email));
        ask(result.choice);
      } catch (moveError) {
        handleFailure(moveError, email, given.organization_name);
      } finally {
        refreshSetups(queryClient);
      }
    });
  }

  function getQuestion() {
    if (!choice) return askedAbout?.id ?? null;
    return destination?.kind === "new" ? "name" : "organization";
  }

  return {
    /** As it is now. */
    setup,
    check: { ...check, change: changeAddress },
    question: getQuestion(),
    isSending,
    error,
    stop,
    /** Nothing is promised to stay as it is once a move may have happened. */
    isTriedAlready: error !== null || unanswered.length > 0,
    unanswered,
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
      !isThereAlready &&
      (choice === null || isChosen) &&
      isNameAccepted,
    isThereAlready,
    hasPlace: isChosen || !!name?.trim(),
    move: () => move(),
  };
}

function isSameName(one: string, other: string) {
  return one.trim().toLowerCase() === other.trim().toLowerCase();
}
