"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { StaffDialog } from "../../StaffDialog";
import {
  describeCredits,
  ORGANIZATION_NAME_MAX_LENGTH,
} from "../../CustomerSetups/helpers";
import { nameInTitle } from "../../CustomerSetups/names";
import { describeState } from "../../CustomerSetups/states";
import { formatDollars } from "../../TeamPlans/helpers";
import { describeDestination, toDestinationTerms } from "../destination";
import { useSaveSetup } from "../useSaveSetup";
import { AboutSetup } from "./AboutSetup";
import { SetupQuestion } from "./SetupQuestion";

interface Props {
  setup: PendingCustomerSetup;
  terms: ChangedCustomerSetup;
  onClose: () => void;
}

export function RenameDialog({ setup, terms, onClose }: Props) {
  const taken = setup.organization_name ?? "";
  const [name, setName] = useState(taken);
  const saving = useSaveSetup({ setup, onSaved: onClose });
  const destination = { kind: "new" as const, name };
  const isAnother =
    !!name.trim() && name.trim().toLowerCase() !== taken.trim().toLowerCase();

  return (
    <StaffDialog
      title={`Another name for ${nameInTitle(taken)}`}
      maxWidth="32rem"
      error={saving.error}
      keepLabel="Not now"
      actionLabel={
        isAnother ? describeDestination(destination) : "Create organization"
      }
      isOff={!isAnother || saving.choice !== null}
      isSending={saving.isSending}
      onAction={() =>
        saving.save({ ...terms, ...toDestinationTerms(destination) })
      }
      onClose={onClose}
    >
      <AboutSetup setup={setup} />
      <Text variant="body" tone="secondary">
        {describeState(setup).sentence}
      </Text>
      <Input
        id="setup-another-name"
        label="Organization"
        labelVariant="body"
        size="small"
        textSize="body-lg"
        autoComplete="off"
        maxLength={ORGANIZATION_NAME_MAX_LENGTH}
        hint="They can rename it afterwards"
        value={name}
        disabled={saving.isSending}
        onChange={(event) => {
          setName(event.target.value);
          saving.reset();
        }}
        wrapperClassName="!mb-0"
      />
      <Text variant="small" tone="muted">
        {[
          "Created now, with everything above.",
          setup.credits && describeCredits(setup)
            ? `The ${formatDollars(setup.credits)} can't be taken back here.`
            : null,
        ]
          .filter(Boolean)
          .join(" ")}
      </Text>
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
