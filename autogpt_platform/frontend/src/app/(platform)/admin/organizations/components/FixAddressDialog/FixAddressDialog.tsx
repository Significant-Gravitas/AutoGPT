"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { AddressCheck } from "../AddressCheck/AddressCheck";
import { ORGANIZATION_NAME_MAX_LENGTH } from "../CustomerSetups/helpers";
import { SetupQuestion } from "../SetupFixes/components/SetupQuestion";
import { StaffDialog } from "../StaffDialog";
import { type OnMoved, useFixAddress } from "./useFixAddress";

interface Props {
  setup: PendingCustomerSetup;
  setups: PendingCustomerSetup[];
  onMoved: OnMoved;
  onShowSetup: (setupID: string) => void;
  onClose: () => void;
}

export function FixAddressDialog({
  setup,
  setups,
  onMoved,
  onShowSetup,
  onClose,
}: Props) {
  const fix = useFixAddress({ setup, setups, onMoved });
  const { check, choice, name } = fix;

  return (
    <StaffDialog
      title="Fix the address"
      maxWidth="32rem"
      error={fix.error}
      keepLabel="Keep it"
      actionLabel="Move it"
      isOff={!fix.isReady}
      isSending={fix.isSending}
      onAction={fix.move}
      onClose={onClose}
    >
      <Text variant="body" weight="medium" className="break-all">
        {setup.email}
      </Text>
      <AddressCheck
        id="setup-new-address"
        label="New address"
        check={check}
        disabled={fix.isSending}
        onShowWaiting={onShowSetup}
      />
      {check.isSettled ? (
        <Text variant="body" tone="secondary" className="break-words">
          {`The setup moves to ${check.checked}, with the same plan, seats, last day and credits.`}
          {setup.gave_access
            ? ` Organizations turn off for ${setup.email}, except one that has a plan. An account that only changed its address keeps them.`
            : null}
        </Text>
      ) : null}
      {name !== null ? (
        <Input
          id="setup-new-organization"
          label="Organization"
          labelVariant="body"
          size="small"
          textSize="body-lg"
          autoComplete="off"
          maxLength={ORGANIZATION_NAME_MAX_LENGTH}
          hint="They can rename it afterwards"
          value={name}
          disabled={fix.isSending}
          onChange={(event) => fix.changeName(event.target.value)}
          wrapperClassName="!mb-0"
        />
      ) : null}
      {choice ? (
        <>
          <Text variant="body" tone="secondary">
            Nothing moves until you answer this.
          </Text>
          <SetupQuestion
            email={check.checked ?? ""}
            choice={choice}
            isSending={fix.isSending}
            onAnswer={fix.answer}
          />
        </>
      ) : null}
    </StaffDialog>
  );
}
