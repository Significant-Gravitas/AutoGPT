import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { AccountCard, getServerFacts } from "../AddressCheck/AccountCard";
import { AccountQuestion } from "../AddressCheck/AccountQuestion";
import { AddressCheck } from "../AddressCheck/AddressCheck";
import { normalizeAddress } from "../AddressCheck/checkAddress";
import { ORGANIZATION_NAME_MAX_LENGTH } from "../CustomerSetups/helpers";
import { DestinationPicker } from "../SetupFixes/components/DestinationPicker";
import { describeNewOne } from "../SetupFixes/newOne";
import {
  describeGivenAtOnce,
  describeMaybeAtOnce,
  describeSoFar,
} from "./helpers";
import type { useFixAddress } from "./useFixAddress";

interface Props {
  fix: ReturnType<typeof useFixAddress>;
  onShowSetup: (setupID: string) => void;
}

/** The new address, and what the server asks before it moves the setup. */
export function MoveForm({ fix, onShowSetup }: Props) {
  const { setup, check, askedAbout, choice, name, isSending } = fix;
  // After a move without an answer it can be at the new address already.
  const turnsOff =
    setup.gave_access && normalizeAddress(setup.email) !== check.checked;
  const soFar = describeSoFar(fix.unanswered);
  const isSettled = check.isSettled && !fix.isThereAlready;
  const atOnce = isSettled
    ? describeGivenAtOnce(setup, check.account, fix.hasPlace)
    : null;

  return (
    <>
      <AddressCheck
        id="setup-new-address"
        label="New address"
        check={check}
        disabled={isSending}
        nothingYet={soFar}
        onShowWaiting={onShowSetup}
      />
      {fix.isThereAlready ? (
        <Text variant="body" tone="secondary">
          The setup waits for this address already.
        </Text>
      ) : null}
      {isSettled ? (
        <Text variant="body" tone="secondary" className="break-words">
          {`The setup moves to ${check.checked}, with the same plan, seats, last day and credits.`}
          {turnsOff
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
          <Text variant="body" className="break-words">
            {describeMaybeAtOnce(setup, fix.hasPlace)}
          </Text>
          <AccountQuestion
            disabled={isSending}
            nothingYet={soFar}
            onConfirm={() => fix.confirm(askedAbout.id)}
          />
        </div>
      ) : null}
      {choice ? (
        <div className="flex flex-col gap-2">
          <Text variant="body" weight="medium">
            Which organization?
          </Text>
          {fix.destination || fix.unanswered.length > 0 ? null : (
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
