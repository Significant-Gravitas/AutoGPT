"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { getOwned, getOwnedWithoutPlan } from "../../AddressCheck/checkAddress";
import { useCheckedAccount } from "../../AddressCheck/useCheckedAccount";
import { nameInTitle, possessive } from "../../CustomerSetups/names";
import { describeState } from "../../CustomerSetups/states";
import { StaffDialog } from "../../StaffDialog";
import {
  describeDestination,
  type Destination,
  toDestinationTerms,
} from "../destination";
import { describeNewOne } from "../newOne";
import { type OnSaved, useSaveSetup } from "../useSaveSetup";
import { AboutSetup, CreditsStay } from "./AboutSetup";
import { DestinationPicker } from "./DestinationPicker";
import { SetupQuestion } from "./SetupQuestion";

interface Props {
  setup: PendingCustomerSetup;
  terms: ChangedCustomerSetup;
  /** The organization that was chosen can't take it any more. */
  isAnother: boolean;
  onSaved: OnSaved;
  onClose: () => void;
}

export function ChooseOrganizationDialog({
  setup,
  terms,
  isAnother,
  onSaved,
  onClose,
}: Props) {
  const [destination, setDestination] = useState<Destination | null>(null);
  const saving = useSaveSetup({ setup, onSaved });
  // Read, not asked for with a save: that would give the plan at once if only
  // one of theirs were left.
  const accountQuery = useCheckedAccount(setup.email);
  const owned = accountQuery.data ? getOwned(accountQuery.data) : [];
  const organizations = accountQuery.data
    ? getOwnedWithoutPlan(accountQuery.data).map((org) => ({
        id: org.org_id,
        name: org.name,
      }))
    : [];
  const whose = possessive(nameInTitle(setup.organization_name));
  // With one of theirs there, the server would take a setup without a name to
  // be for that one.
  const canLeaveToThem = isAnother && owned.length === 0;
  const isReady =
    destination !== null &&
    (destination.kind === "theirs" ||
      !!destination.name.trim() ||
      canLeaveToThem);

  function choose(next: Destination) {
    setDestination(next);
    saving.reset();
  }

  return (
    <StaffDialog
      title={
        isAnother
          ? `Where does ${whose} plan go?`
          : `Which one gets ${whose} plan?`
      }
      maxWidth="32rem"
      error={saving.error}
      keepLabel="Not now"
      actionLabel={
        destination && isReady ? describeDestination(destination) : "Choose"
      }
      isOff={!isReady || saving.choice !== null}
      isSending={saving.isSending}
      onAction={() => {
        if (destination) {
          saving.save({ ...terms, ...toDestinationTerms(destination) });
        }
      }}
      onClose={onClose}
    >
      <AboutSetup setup={setup} />
      {isAnother ? (
        <Text variant="body" tone="secondary">
          {describeState(setup).sentence.replace(
            /\.$/,
            ", so this can't go on it.",
          )}
        </Text>
      ) : null}
      {accountQuery.isFetching ? (
        <div className="flex flex-col gap-2" aria-busy="true">
          <Skeleton className="h-16 w-full rounded-xl" />
          <Skeleton className="h-16 w-full rounded-xl" />
        </div>
      ) : accountQuery.isError ? (
        <div className="flex items-center justify-between gap-3">
          <Text variant="body" tone="secondary">
            {"Couldn't check this address."}
          </Text>
          <Button
            type="button"
            variant="secondary"
            size="small"
            onClick={() => void accountQuery.refetch()}
            className="shrink-0"
          >
            Try again
          </Button>
        </div>
      ) : (
        <DestinationPicker
          organizations={organizations}
          value={destination}
          onChange={choose}
          newNote={
            isAnother
              ? canLeaveToThem
                ? "You name it, or leave it to them."
                : "You name it."
              : describeNewOne(owned.length)
          }
          disabled={saving.isSending}
        />
      )}
      <CreditsStay setup={setup} />
      {saving.choice ? (
        <SetupQuestion
          email={setup.email}
          choice={saving.choice}
          isSending={saving.isSending}
          onAnswer={saving.answer}
        />
      ) : null}
    </StaffDialog>
  );
}
