"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { CancelSetupDialog } from "./CustomerSetups/components/CancelSetupDialog/CancelSetupDialog";
import { ChangeSetupDialog } from "./CustomerSetups/components/ChangeSetupDialog/ChangeSetupDialog";
import type { SetupFix } from "./CustomerSetups/states";
import { FixAddressDialog } from "./FixAddressDialog/FixAddressDialog";
import type { OnMoved } from "./FixAddressDialog/useFixAddress";
import { SetupFixDialog } from "./SetupFixes/SetupFixDialog";
import type { OnSaved } from "./SetupFixes/useSaveSetup";
import type { SetupAction } from "./SetupRecord/SetupRecord";

interface Props {
  setup: PendingCustomerSetup;
  job: Exclude<SetupFix, "open-account"> | SetupAction;
  setups: PendingCustomerSetup[];
  onSaved: OnSaved;
  onMoved: OnMoved;
  onCanceled: () => void;
  onShowSetup: (setupID: string) => void;
  onLookUp: (email: string) => void;
  onClose: () => void;
}

export function SetupDialog({
  setup,
  job,
  setups,
  onSaved,
  onMoved,
  onCanceled,
  onShowSetup,
  onLookUp,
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
    case "fix-address":
      return (
        <FixAddressDialog
          setup={setup}
          setups={setups}
          onMoved={onMoved}
          onShowSetup={onShowSetup}
          onLookUp={onLookUp}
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
