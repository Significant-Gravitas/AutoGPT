"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import type { FormEvent } from "react";
import { CustomerSetupFields } from "../CustomerSetupFields/CustomerSetupFields";
import { SetupChoiceNotice } from "../SetupChoiceNotice";
import { useChangeSetupDialog } from "./useChangeSetupDialog";

interface Props {
  setup: PendingCustomerSetup;
}

export function ChangeSetupDialog({ setup }: Props) {
  const dialog = useChangeSetupDialog(setup);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void dialog.save();
  }

  return (
    <Dialog
      title={`Setup for ${setup.email}`}
      styling={{ maxWidth: "640px" }}
      controlled={{ isOpen: dialog.isOpen, set: dialog.handleOpenChange }}
    >
      <Dialog.Trigger>
        <Button
          variant="secondary"
          size="small"
          aria-label={`Change the setup for ${setup.email}`}
        >
          Change
        </Button>
      </Dialog.Trigger>
      <Dialog.Content>
        <form
          onSubmit={handleSubmit}
          className="flex flex-col gap-4 px-1 pb-4 md:pb-1"
        >
          <CustomerSetupFields
            idPrefix={`setup-${setup.id}`}
            form={dialog.form}
            onChange={dialog.update}
            disabled={dialog.isSaving}
          />
          {dialog.error ? (
            <Alert variant="error">
              <AlertDescription>{dialog.error}</AlertDescription>
            </Alert>
          ) : null}
          {dialog.choice ? (
            <SetupChoiceNotice
              choice={dialog.choice}
              isSaving={dialog.isSaving}
              onConfirmAccount={dialog.confirmAccount}
              onUse={dialog.saveFor}
              onCreate={dialog.saveAnother}
            />
          ) : null}
          <Dialog.Footer>
            <Button
              type="button"
              variant="secondary"
              size="small"
              disabled={dialog.isSaving}
              onClick={dialog.close}
            >
              Close
            </Button>
            <Button
              type="submit"
              variant="primary"
              size="small"
              loading={dialog.isSaving}
              disabled={!dialog.canSave}
            >
              Save setup
            </Button>
          </Dialog.Footer>
        </form>
      </Dialog.Content>
    </Dialog>
  );
}
