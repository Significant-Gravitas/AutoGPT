"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { FactLine } from "../../../FactLine";
import { OrganizationField } from "../../../PlanFields/OrganizationField";
import { PlanFields } from "../../../PlanFields/PlanFields";
import { SetupQuestion } from "../../../SetupFixes/components/SetupQuestion";
import { type OnSaved, useSaveSetup } from "../../../SetupFixes/useSaveSetup";
import { StaffDialog } from "../../../StaffDialog";
import { getSetupForm, type SetupForm, toSetupTerms } from "../../form";
import { getChangeLines } from "./helpers";

interface Props {
  setup: PendingCustomerSetup;
  onSaved: OnSaved;
  onClose: () => void;
}

export function ChangeSetupDialog({ setup, onSaved, onClose }: Props) {
  const [form, setForm] = useState(() => getSetupForm(setup));
  const saving = useSaveSetup({ setup, onSaved });
  const terms = toSetupTerms(form);
  const idPrefix = `setup-${setup.id}`;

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
      <PlanFields
        idPrefix={idPrefix}
        form={form}
        onChange={update}
        organization={
          <OrganizationField
            idPrefix={idPrefix}
            form={form}
            onChange={update}
          />
        }
        isInDialog
        disabled={saving.isSending}
      />
      {terms ? (
        <dl
          aria-label="After the change"
          className="flex flex-col divide-y divide-separator rounded-xl border border-border-base px-4"
        >
          {getChangeLines(setup, terms).map((line) => (
            <FactLine key={line.label} {...line} />
          ))}
        </dl>
      ) : null}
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
