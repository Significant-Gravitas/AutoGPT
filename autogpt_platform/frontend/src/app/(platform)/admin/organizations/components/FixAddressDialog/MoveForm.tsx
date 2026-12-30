import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { AccountCard, getServerFacts } from "../AddressCheck/AccountCard";
import { AccountQuestion } from "../AddressCheck/AccountQuestion";
import { AddressCheck } from "../AddressCheck/AddressCheck";
import { ORGANIZATION_NAME_MAX_LENGTH } from "../CustomerSetups/helpers";
import { DestinationPicker } from "../SetupFixes/components/DestinationPicker";
import { describeNewOne } from "../SetupFixes/newOne";
import { describeGivenAtOnce } from "./helpers";
import type { useFixAddress } from "./useFixAddress";

const NOTHING_YET = "Nothing has moved yet.";

interface Props {
  setup: PendingCustomerSetup;
  fix: ReturnType<typeof useFixAddress>;
  onShowSetup: (setupID: string) => void;
}

/** The new address, and what the server asks before it moves the setup. */
export function MoveForm({ setup, fix, onShowSetup }: Props) {
  const { check, askedAbout, choice, name, isSending } = fix;
  const atOnce = check.isSettled
    ? describeGivenAtOnce(setup, check.account)
    : null;

  return (
    <>
      <AddressCheck
        id="setup-new-address"
        label="New address"
        check={check}
        disabled={isSending}
        nothingYet={NOTHING_YET}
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
            disabled={isSending}
            nothingYet={NOTHING_YET}
            onConfirm={() => fix.confirm(askedAbout.id)}
          />
        </div>
      ) : null}
      {choice ? (
        <div className="flex flex-col gap-2">
          <Text variant="body" weight="medium">
            Which organization?
          </Text>
          {fix.destination ? null : (
            <Text variant="body" tone="secondary">
              Nothing moves until you choose.
            </Text>
          )}
          <DestinationPicker
            organizations={choice.without_plan ?? []}
            value={fix.destination}
            onChange={fix.choose}
            newNote={describeNewOne()}
            disabled={isSending}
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
          disabled={isSending}
          onChange={(event) => fix.changeName(event.target.value)}
          wrapperClassName="!mb-0"
        />
      ) : null}
    </>
  );
}
