"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { SetupQuestion } from "../../../SetupFixes/components/SetupQuestion";
import { useSaveSetup } from "../../../SetupFixes/useSaveSetup";
import { StaffDialog } from "../../../StaffDialog";
import { getSetupForm, type SetupForm, toSetupTerms } from "../../helpers";
import { CustomerSetupFields } from "../CustomerSetupFields/CustomerSetupFields";

interface Props {
  setup: PendingCustomerSetup;
  onClose: () => void;
}

export function ChangeSetupDialog({ setup, onClose }: Props) {
  const [form, setForm] = useState(() => getSetupForm(setup));
  const saving = useSaveSetup({ setup, onSaved: onClose });
  const terms = toSetupTerms(form);

  function update(patch: Partial<SetupForm>) {
    setForm((current) => ({ ...current, ...patch }));
    saving.reset();
  }

  return (
    <StaffDialog
      title="Change this setup"
      maxWidth="40rem"
      error={saving.error}
      keepLabel="Close"
      actionLabel="Save setup"
      isOff={!terms || saving.choice !== null}
      isSending={saving.isSending}
      onAction={() => {
        if (terms) saving.save(terms);
      }}
      onClose={onClose}
    >
      <Text variant="body" weight="medium" className="break-all">
        {setup.email}
      </Text>
      <CustomerSetupFields
        idPrefix={`setup-${setup.id}`}
        form={form}
        onChange={update}
        disabled={saving.isSending}
      />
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
