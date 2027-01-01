"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { pluralize } from "../../../../users/helpers";
import { countDaysPast, formatLastDay, parseLastDay } from "../../../dates";
import { nameInTitle, possessive } from "../../CustomerSetups/names";
import { NowAfterHeader, NowAfterRow } from "../../NowAfter";
import { StaffDialog } from "../../StaffDialog";
import { type OnSaved, useSaveSetup } from "../useSaveSetup";
import { useSavedAgain } from "../useSavedAgain";
import { AboutSetup, CreditsStay } from "./AboutSetup";
import { SetupQuestion } from "./SetupQuestion";

interface Props {
  setup: PendingCustomerSetup;
  terms: ChangedCustomerSetup;
  onSaved: OnSaved;
  onClose: () => void;
}

export function MoveLastDayDialog({ setup, terms, onSaved, onClose }: Props) {
  const [day, setDay] = useState("");
  const saving = useSaveSetup({ setup, onSaved });
  const again = useSavedAgain(setup, saving.choice);
  const endsAt = parseLastDay(day);
  const hasPassed = endsAt !== null && endsAt <= new Date();

  return (
    <StaffDialog
      title={`Move ${possessive(nameInTitle(setup.organization_name))} last day`}
      maxWidth="34rem"
      error={saving.error}
      keepLabel="Not now"
      actionLabel={
        endsAt && !hasPassed
          ? `Move it to ${formatLastDay(endsAt)}`
          : "Move the last day"
      }
      isOff={!endsAt || hasPassed || again.isChecking || saving.choice !== null}
      isSending={saving.isSending}
      onAction={() => saving.save({ ...terms, ends_at: endsAt })}
      onClose={onClose}
    >
      <AboutSetup setup={setup} />
      <div className="flex flex-col">
        <NowAfterHeader />
        <NowAfterRow
          label="Last day"
          now={setup.ends_at ? formatLastDay(setup.ends_at) : "No last day"}
          note={
            setup.ends_at
              ? `Passed ${pluralize(countDaysPast(setup.ends_at), "day")} ago`
              : undefined
          }
          change={endsAt && !hasPassed ? "more" : undefined}
        >
          <Input
            id="setup-last-day"
            label="Last day"
            hideLabel
            type="date"
            size="small"
            textSize="body-lg"
            value={day}
            disabled={saving.isSending}
            onChange={(event) => {
              setDay(event.target.value);
              saving.reset();
            }}
            wrapperClassName="!mb-0"
          />
        </NowAfterRow>
      </div>
      {hasPassed ? (
        <Text variant="small" tone="error">
          {"The plan's last day has already passed"}
        </Text>
      ) : null}
      {again.isChecking ? null : (
        <Text variant="body" tone="secondary">
          {again.isTheirs ? "They have signed up. " : null}
          {again.whatFollows}
        </Text>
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
