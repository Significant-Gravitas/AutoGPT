"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { CancelSetupDialog } from "./CustomerSetups/components/CancelSetupDialog/CancelSetupDialog";
import { ChangeSetupDialog } from "./CustomerSetups/components/ChangeSetupDialog/ChangeSetupDialog";
import type { SetupFix } from "./CustomerSetups/states";
import { FixAddressDialog } from "./FixAddressDialog/FixAddressDialog";
import { SetupFixDialog } from "./SetupFixes/SetupFixDialog";
import type { SetupAction } from "./SetupRecord/SetupRecord";

interface Props {
  setup: PendingCustomerSetup;
  job: Exclude<SetupFix, "open-account"> | SetupAction;
  setups: PendingCustomerSetup[];
  onClose: () => void;
}

export function SetupDialog({ setup, job, setups, onClose }: Props) {
  switch (job) {
    case "change":
      return <ChangeSetupDialog setup={setup} onClose={onClose} />;
    case "cancel":
      return <CancelSetupDialog setup={setup} onClose={onClose} />;
    case "fix-address":
      return (
        <FixAddressDialog setup={setup} setups={setups} onClose={onClose} />
      );
    default:
      return <SetupFixDialog setup={setup} fix={job} onClose={onClose} />;
  }
}
