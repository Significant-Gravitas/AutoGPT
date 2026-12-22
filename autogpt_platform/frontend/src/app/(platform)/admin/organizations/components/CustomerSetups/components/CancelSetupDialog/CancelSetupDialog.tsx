"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useCancelSetupDialog } from "./useCancelSetupDialog";

interface Props {
  setup: PendingCustomerSetup;
}

export function CancelSetupDialog({ setup }: Props) {
  const dialog = useCancelSetupDialog(setup);

  return (
    <Dialog
      title={`Cancel the setup for ${setup.email}?`}
      styling={{ maxWidth: "440px" }}
      controlled={{ isOpen: dialog.isOpen, set: dialog.setIsOpen }}
    >
      <Dialog.Trigger>
        <Button variant="secondary" size="small">
          Cancel setup
        </Button>
      </Dialog.Trigger>
      <Dialog.Content>
        <Text variant="body" tone="secondary">
          {setup.state === PendingCustomerSetupState.organization
            ? "They get no plan, seats or credits, and organizations turn off for them if this setup turned them on."
            : "They get no plan, seats or credits from it."}
        </Text>
        <Dialog.Footer>
          <Button
            variant="secondary"
            size="small"
            disabled={dialog.isCanceling}
            onClick={() => dialog.setIsOpen(false)}
          >
            Keep it
          </Button>
          <Button
            variant="destructive"
            size="small"
            loading={dialog.isCanceling}
            onClick={() => void dialog.confirm()}
          >
            Cancel setup
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
