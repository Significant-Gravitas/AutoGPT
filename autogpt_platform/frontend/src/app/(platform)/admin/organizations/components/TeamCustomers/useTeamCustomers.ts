"use client";

import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { getAdminUsersHref } from "../../../users/helpers";
import { lookUpUser } from "../../../users/useAdminUserLookup";
import type { TabID } from "../CustomerList/helpers";
import type { SetupFix } from "../CustomerSetups/states";
import { useWaitingSetups } from "../CustomerSetups/useWaitingSetups";
import type { SetupAction } from "../SetupRecord/SetupRecord";

type Panel = { kind: "set-up" } | { kind: "record"; setupID: string };

interface OpenDialog {
  // As it was when the dialog opened: it leaves the list once it is given or
  // canceled, and the dialog still has to say what came of it.
  setup: PendingCustomerSetup;
  job: Exclude<SetupFix, "open-account"> | SetupAction;
}

export function useTeamCustomers() {
  const { toast } = useToast();
  const router = useRouter();
  const waiting = useWaitingSetups();
  const [tab, setTab] = useState<TabID>("all");
  const [panel, setPanel] = useState<Panel | null>(null);
  const [dialog, setDialog] = useState<OpenDialog | null>(null);
  const openSetup =
    panel?.kind === "record"
      ? waiting.setups?.find((setup) => setup.id === panel.setupID)
      : undefined;

  // By the account's id: the address of a page is kept in histories and logs,
  // so a customer's email address stays out of it.
  async function openAccount(email: string) {
    try {
      const user = await lookUpUser({ kind: "email", value: email });
      if (user) {
        router.push(getAdminUsersHref(user.id));
        return;
      }
      toast({
        title: `No account signs in with ${email}.`,
        variant: "destructive",
      });
    } catch {
      toast({
        title: "Couldn't open the account",
        description: "Try again.",
        variant: "destructive",
      });
    }
  }

  function fix(setup: PendingCustomerSetup, kind: SetupFix) {
    if (kind === "open-account") {
      void openAccount(setup.email);
      return;
    }
    setDialog({ setup, job: kind });
  }

  function handleSaved(result: CustomerSetupResult) {
    setPanel(null);
    if (result.pending) setTab("waiting");
  }

  return {
    ...waiting,
    tab,
    setTab,
    openSetup,
    isSettingUp: panel?.kind === "set-up",
    setUp: () => setPanel({ kind: "set-up" }),
    open: (setup: PendingCustomerSetup) =>
      setPanel({ kind: "record", setupID: setup.id }),
    closePanel: () => setPanel(null),
    handleSaved,
    dialog,
    fix,
    act: (setup: PendingCustomerSetup, job: SetupAction) =>
      setDialog({ setup, job }),
    closeDialog: () => setDialog(null),
    showInstead: (setupID: string) => {
      setDialog(null);
      setPanel({ kind: "record", setupID });
    },
  };
}
