"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { AddressCheck } from "../AddressCheck/AddressCheck";
import { AccountCard, getServerFacts } from "../AddressCheck/AccountCard";
import { AccountQuestion } from "../AddressCheck/AccountQuestion";
import { ORGANIZATION_NAME_MAX_LENGTH } from "../CustomerSetups/helpers";
import { DestinationPicker } from "../SetupFixes/components/DestinationPicker";
import { describeNewOne } from "../SetupFixes/newOne";
import { StaffDialog } from "../StaffDialog";
import { describeGivenAtOnce } from "./helpers";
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
  const { check, askedAbout, choice, name } = fix;
  const atOnce = check.isSettled
    ? describeGivenAtOnce(setup, check.account)
    : null;

  if (fix.isTooLate) {
    return (
      <StaffDialog
        title="Fix the address"
        maxWidth="32rem"
        keepLabel="Close"
        isSending={false}
        onClose={onClose}
      >
        <Address>{setup.email}</Address>
        <Text variant="body" tone="secondary">
          {
            "The plan's last day has already passed. Change the last day first, then fix the address."
          }
        </Text>
      </StaffDialog>
    );
  }

  return (
    <StaffDialog
      title="Fix the address"
      maxWidth="32rem"
      error={fix.error}
      question={
        choice
          ? fix.destination?.kind === "new"
            ? "name"
            : "organization"
          : (askedAbout?.id ?? null)
      }
      keepLabel={fix.isTriedAlready ? "Close" : "Keep it"}
      actionLabel={fix.isTriedAlready ? "Try again" : "Move it"}
      isOff={!fix.isReady}
      isSending={fix.isSending}
      onAction={fix.move}
      onClose={onClose}
    >
      <Address>{setup.email}</Address>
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
      {atOnce ? (
        <Text variant="body" className="break-words">
          {atOnce}
        </Text>
      ) : null}
      {askedAbout ? (
        <div className="flex flex-col gap-3">
          <AccountCard
            email={check.checked ?? ""}
            facts={getServerFacts(askedAbout)}
          />
          <AccountQuestion
            disabled={fix.isSending}
            onConfirm={() => fix.confirm(askedAbout.id)}
          />
        </div>
      ) : null}
      {choice ? (
        <div className="flex flex-col gap-2">
          <Text variant="body" weight="medium">
            Which organization?
          </Text>
          <Text variant="body" tone="secondary">
            Nothing moves until you choose.
          </Text>
          <DestinationPicker
            organizations={choice.without_plan ?? []}
            value={fix.destination}
            onChange={fix.choose}
            newNote={describeNewOne()}
            disabled={fix.isSending}
          />
        </div>
      ) : null}
      {name !== null && !choice ? (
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
    </StaffDialog>
  );
}

function Address({ children }: { children: string }) {
  return (
    <Text variant="body" weight="medium" className="break-all">
      {children}
    </Text>
  );
}
