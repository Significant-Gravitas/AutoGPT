"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Text } from "@/components/atoms/Text/Text";
import { AddressCheck } from "../AddressCheck/AddressCheck";
import { SetupQuestion } from "../SetupFixes/components/SetupQuestion";
import { StaffDialog } from "../StaffDialog";
import { useFixAddress } from "./useFixAddress";

interface Props {
  setup: PendingCustomerSetup;
  setups: PendingCustomerSetup[];
  onSaved: (
    email: string,
    result: CustomerSetupResult,
    terms: ChangedCustomerSetup,
  ) => void;
  onClose: () => void;
}

export function FixAddressDialog({ setup, setups, onSaved, onClose }: Props) {
  const fix = useFixAddress({ setup, setups, onSaved });
  const { check } = fix;
  // The server refuses to save such terms, which it would do only once the
  // old setup is canceled.
  const hasEnded = setup.ends_at !== null && setup.ends_at <= new Date();

  return (
    <StaffDialog
      title="Fix the address"
      maxWidth="32rem"
      error={fix.error}
      keepLabel={fix.isCanceled ? "Close" : "Keep it"}
      actionLabel={fix.isCanceled ? "Try again" : "Move it"}
      isOff={!check.isSettled || hasEnded || fix.choice !== null}
      isSending={fix.isSending}
      isHeld={fix.isCanceled}
      onAction={fix.move}
      onClose={onClose}
    >
      <Text variant="body" weight="medium" className="break-all">
        {setup.email}
      </Text>
      {hasEnded ? (
        <Text variant="body" tone="secondary">
          {
            "The plan's last day has already passed. Change the last day first, then fix the address."
          }
        </Text>
      ) : (
        <>
          <AddressCheck
            id="setup-new-address"
            label="New address"
            check={check}
            disabled={fix.isSending}
          />
          {check.isSettled && !fix.isCanceled ? (
            <Text variant="body" tone="secondary" className="break-words">
              {[
                `The setup moves to ${check.checked}, with the same plan, seats, last day and credits.`,
                setup.gave_access
                  ? `Organizations turn off for ${setup.email}.`
                  : null,
              ]
                .filter(Boolean)
                .join(" ")}
            </Text>
          ) : null}
        </>
      )}
      {fix.choice ? (
        <Text variant="body" tone="secondary" className="break-words">
          {`The setup for ${setup.email} is canceled. Nothing is saved for ${check.checked} until you answer this.`}
        </Text>
      ) : null}
      {fix.choice ? (
        <SetupQuestion
          email={check.checked ?? ""}
          choice={fix.choice}
          isSending={fix.isSending}
          onAnswer={fix.answer}
        />
      ) : null}
    </StaffDialog>
  );
}
