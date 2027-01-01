"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Text } from "@/components/atoms/Text/Text";
import { nameInTitle } from "../../CustomerSetups/names";
import { EffectLine } from "../../EffectLine";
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

export function GiveAgainDialog({ setup, terms, onSaved, onClose }: Props) {
  const saving = useSaveSetup({ setup, onSaved });
  const again = useSavedAgain(setup, saving.choice);

  return (
    <StaffDialog
      title={`Give ${nameInTitle(setup.organization_name)} its plan again?`}
      maxWidth="32rem"
      error={saving.error}
      keepLabel="Leave it off"
      actionLabel="Give it again"
      isOff={again.isChecking || saving.choice !== null}
      isSending={saving.isSending}
      onAction={() => saving.save(terms)}
      onClose={onClose}
    >
      <AboutSetup setup={setup} />
      {again.isChecking ? null : again.isTheirs ? (
        <ul className="flex flex-col gap-2">
          <EffectLine>Organizations turn back on for them.</EffectLine>
          <EffectLine>{again.whatFollows}</EffectLine>
        </ul>
      ) : (
        <Text variant="body" tone="secondary" className="break-words">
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
