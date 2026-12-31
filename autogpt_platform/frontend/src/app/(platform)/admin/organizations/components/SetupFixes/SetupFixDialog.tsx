"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { ChangeSetupDialog } from "../CustomerSetups/components/ChangeSetupDialog/ChangeSetupDialog";
import { toUnchangedTerms } from "../CustomerSetups/helpers";
import type { SetupFix } from "../CustomerSetups/states";
import { ChooseOrganizationDialog } from "./components/ChooseOrganizationDialog";
import { GiveAgainDialog } from "./components/GiveAgainDialog";
import { MoveLastDayDialog } from "./components/MoveLastDayDialog";
import { RenameDialog } from "./components/RenameDialog";

interface Props {
  setup: PendingCustomerSetup;
  fix: Exclude<SetupFix, "open-account">;
  onClose: () => void;
}

/** The small dialog that gets a stuck setup going again. */
export function SetupFixDialog({ setup, fix, onClose }: Props) {
  const terms = toUnchangedTerms(setup);
  // The tier has to go with a save, and this page doesn't know it: staff choose
  // one.
  if (!terms) return <ChangeSetupDialog setup={setup} onClose={onClose} />;
  const props = { setup, terms, onClose };

  switch (fix) {
    case "rename":
      return <RenameDialog {...props} />;
    case "choose":
      return <ChooseOrganizationDialog {...props} isAnother={false} />;
    case "choose-another":
      return <ChooseOrganizationDialog {...props} isAnother />;
    case "last-day":
      return <MoveLastDayDialog {...props} />;
    case "give-again":
      return <GiveAgainDialog {...props} />;
  }
}
