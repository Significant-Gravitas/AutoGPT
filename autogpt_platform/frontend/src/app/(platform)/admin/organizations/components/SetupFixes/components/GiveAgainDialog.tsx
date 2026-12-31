"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useCheckedAccount } from "../../AddressCheck/useCheckedAccount";
import { nameInTitle } from "../../CustomerSetups/names";
import { EffectLine } from "../../EffectLine";
import { StaffDialog } from "../../StaffDialog";
import { type OnSaved, useSaveSetup } from "../useSaveSetup";
import { describeWhereItGoes } from "../whereItGoes";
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
  const accountQuery = useCheckedAccount(setup.email);

  return (
    <StaffDialog
      title={`Give ${nameInTitle(setup.organization_name)} its plan again?`}
      maxWidth="32rem"
      error={saving.error}
      keepLabel="Leave it off"
      actionLabel="Give it again"
      isOff={saving.choice !== null}
      isSending={saving.isSending}
      onAction={() => saving.save(terms)}
      onClose={onClose}
    >
      <AboutSetup setup={setup} />
      <ul className="flex flex-col gap-2">
        <EffectLine>Organizations turn back on for them.</EffectLine>
        <EffectLine>{describeWhereItGoes(setup, accountQuery.data)}</EffectLine>
      </ul>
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
