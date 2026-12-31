"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { CancelSetupDialog } from "./CustomerSetups/components/CancelSetupDialog/CancelSetupDialog";
import { ChangeSetupDialog } from "./CustomerSetups/components/ChangeSetupDialog/ChangeSetupDialog";
import type { SetupFix } from "./CustomerSetups/states";
import { SetupFixDialog } from "./SetupFixes/SetupFixDialog";
import type { OnSaved } from "./SetupFixes/useSaveSetup";
import type { SetupAction } from "./SetupRecord/SetupRecord";

interface Props {
  setup: PendingCustomerSetup;
  job: Exclude<SetupFix, "open-account"> | SetupAction;
  onSaved: OnSaved;
  onCanceled: () => void;
  onClose: () => void;
}

export function SetupDialog({
  setup,
  job,
  onSaved,
  onCanceled,
  onClose,
}: Props) {
  switch (job) {
    case "change":
      return (
        <ChangeSetupDialog setup={setup} onSaved={onSaved} onClose={onClose} />
      );
    case "cancel":
      return (
        <CancelSetupDialog
          setup={setup}
          onCanceled={onCanceled}
          onClose={onClose}
        />
      );
    default:
      return (
        <SetupFixDialog
          setup={setup}
          fix={job}
          onSaved={onSaved}
          onClose={onClose}
        />
      );
  }
}
