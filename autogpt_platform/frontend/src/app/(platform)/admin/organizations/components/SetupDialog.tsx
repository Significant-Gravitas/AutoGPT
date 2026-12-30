"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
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
  /** With the address it was saved for, which may be a new one. */
  onSaved: (
    email: string,
    result: CustomerSetupResult,
    terms: ChangedCustomerSetup,
  ) => void;
  onCanceled: () => void;
  onShowSetup: (setupID: string) => void;
  onClose: () => void;
}

export function SetupDialog({
  setup,
  job,
  setups,
  onSaved,
  onCanceled,
  onShowSetup,
  onClose,
}: Props) {
  function handleSaved(
    result: CustomerSetupResult,
    terms: ChangedCustomerSetup,
  ) {
    onSaved(setup.email, result, terms);
  }

  switch (job) {
    case "change":
      return (
        <ChangeSetupDialog
          setup={setup}
          onSaved={handleSaved}
          onClose={onClose}
        />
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
          onSaved={onSaved}
          onShowSetup={onShowSetup}
          onClose={onClose}
        />
      );
    default:
      return (
        <SetupFixDialog
          setup={setup}
          fix={job}
          onSaved={handleSaved}
          onClose={onClose}
        />
      );
  }
}
