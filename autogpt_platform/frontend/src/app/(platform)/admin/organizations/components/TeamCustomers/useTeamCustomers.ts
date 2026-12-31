"use client";

import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { OrgAccessGrantInfo } from "@/app/api/__generated__/models/orgAccessGrantInfo";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import {
  ACCOUNT_QUERY_PARAM,
  SET_UP_QUERY_PARAM,
  SOMEBODY_NEW,
} from "../../helpers";
import { describeRefusal } from "../../failures";
import { useTakeParam } from "../../useTakeParam";
import { getAdminUsersHref } from "../../../users/helpers";
import { lookUpUser } from "../../../users/useAdminUserLookup";
import { findUser } from "../AddressCheck/checkAddress";
import type { CustomerJob } from "../CustomerRecord/components/CustomerDialogs";
import type { TabID } from "../CustomerList/helpers";
import { describeSaved } from "../CustomerSetups/helpers";
import { needsStaff, type SetupFix } from "../CustomerSetups/states";
import { useWaitingSetups } from "../CustomerSetups/useWaitingSetups";
import type { Saved } from "../Receipt/helpers";
import type { SetupAction } from "../SetupRecord/SetupRecord";
import { useHeaderFocus } from "./useHeaderFocus";
import { useStaffToast } from "../../useStaffToast";

interface Organization {
  id: string;
  name: string;
}

type Panel =
  | { kind: "set-up"; email?: string }
  | {
      kind: "customer";
      organization: Organization;
      job?: CustomerJob;
      invoice?: string;
    }
  | { kind: "record"; setupID: string }
  | { kind: "receipt"; saved: Saved };

interface OpenDialog {
  // As it was when the dialog opened: it leaves the list once it is given or
  // canceled, and the dialog still has to say what came of it.
  setup: PendingCustomerSetup;
  job: Exclude<SetupFix, "open-account"> | SetupAction;
}

export function useTeamCustomers() {
  const { toast } = useStaffToast();
  const router = useRouter();
  const waiting = useWaitingSetups();
  const [tab, setTab] = useState<TabID>("all");
  const [search, setSearch] = useState("");
  // Set on any edit, clearing included: the address of a link's account never
  // comes over it.
  const wasSearchEdited = useRef(false);
  const [panel, setPanel] = useState<Panel | null>(null);
  const [dialog, setDialog] = useState<OpenDialog | null>(null);
  const [access, setAccess] = useState<"turn-on" | OrgAccessGrantInfo | null>(
    null,
  );
  const receipt = panel?.kind === "receipt" ? panel.saved : null;
  const shownID =
    panel?.kind === "record" ? panel.setupID : receipt?.result.pending?.id;
  const shownSetup = waiting.setups?.find((setup) => setup.id === shownID);

  // Only by a list that was loaded after the save: before that, one that was
  // moved has its old address there.
  const isListNewer = !!receipt && waiting.loadedAt > receipt.savedAt.getTime();
  const isReceiptGone = isListNewer && !!receipt.result.pending && !shownSetup;
  useHeaderFocus(panel !== null && (panel.kind !== "record" || !!shownSetup));

  async function openSetUpFor(userID: string) {
    if (userID === SOMEBODY_NEW) {
      setPanel({ kind: "set-up" });
      return;
    }
    const email = await loadEmail(userID);
    // Not over what staff opened while it loaded.
    setPanel((current) => current ?? { kind: "set-up", email });
  }

  async function searchFor(account: string) {
    // An older link holds the address itself.
    const email = account.includes("@") ? account : await loadEmail(account);
    // Not over what staff did with the search while it loaded.
    if (email && !wasSearchEdited.current) setSearch(email);
  }

  function changeSearch(value: string) {
    wasSearchEdited.current = true;
    setSearch(value);
  }

  async function loadEmail(userID: string) {
    const user = await lookUpUser({ kind: "id", value: userID }).catch(
      () => null,
    );
    if (!user) {
      toast({
        title: "Couldn't load the account",
        description: "Type its address instead.",
        variant: "destructive",
      });
    }
    return user?.email;
  }

  // Admin > Users sends staff here to set an account up, by its id.
  useTakeParam(SET_UP_QUERY_PARAM, (userID) => void openSetUpFor(userID));

  // And to an account's organizations.
  useTakeParam(ACCOUNT_QUERY_PARAM, (account) => void searchFor(account));

  // By the account's id: the address of a page is kept in histories and logs,
  // so a customer's email address stays out of it.
  async function openAccount(email: string) {
    try {
      const user = await findUser(email);
      if (user) {
        router.push(getAdminUsersHref(user.id));
        return;
      }
      toast({
        title: `No account signs in with ${email}.`,
        variant: "destructive",
      });
    } catch (error) {
      toast({
        title: "Couldn't open the account",
        description: describeRefusal(error) ?? "Try again.",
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

  function showReceipt(
    email: string,
    result: CustomerSetupResult,
    terms: ChangedCustomerSetup,
  ) {
    setPanel({
      kind: "receipt",
      saved: { email, result, terms, savedAt: new Date() },
    });
    if (result.pending) {
      setTab(needsStaff(result.pending) ? "needs-you" : "waiting");
    }
  }

  // A setup that waits on keeps its record or receipt, which says how it is
  // now. One that was given gets a receipt.
  function handleDialogSaved(
    result: CustomerSetupResult,
    terms: ChangedCustomerSetup,
  ) {
    if (!dialog) return;
    setDialog(null);
    if (result.organization) {
      showReceipt(dialog.setup.email, result, terms);
    } else if (result.pending) {
      toast({ ...describeSaved(result.pending), variant: "success" });
    }
  }

  function handleMoved(...moved: Parameters<typeof showReceipt>) {
    setDialog(null);
    showReceipt(...moved);
  }

  function handleCanceled() {
    setDialog(null);
    setPanel(null);
  }

  return {
    ...waiting,
    tab,
    setTab,
    search,
    setSearch: changeSearch,
    receipt,
    isReceiptGone,
    receiptSetup: isListNewer ? shownSetup : undefined,
    shownSetup,
    settingUp: panel?.kind === "set-up" ? panel : null,
    setUp: (email?: string) => setPanel({ kind: "set-up", email }),
    isTurningOn: access === "turn-on",
    turningOff: access === "turn-on" ? null : access,
    askToTurnOn: () => setAccess("turn-on"),
    askToTurnOff: (grant: OrgAccessGrantInfo) => setAccess(grant),
    closeAccess: () => setAccess(null),
    setUpInstead: (email?: string) => {
      setAccess(null);
      setPanel({ kind: "set-up", email });
    },
    customer: panel?.kind === "customer" ? panel : null,
    openCustomer: (
      organization: Organization,
      job?: CustomerJob,
      invoice?: string,
    ) => setPanel({ kind: "customer", organization, job, invoice }),
    isRecordOpen: panel?.kind === "record",
    show: (setupID: string) => setPanel({ kind: "record", setupID }),
    closePanel: () => setPanel(null),
    showReceipt,
    handleDialogSaved,
    handleMoved,
    handleCanceled,
    dialog,
    fix,
    act: (setup: PendingCustomerSetup, job: SetupAction) =>
      setDialog({ setup, job }),
    closeDialog: () => setDialog(null),
    lookUp: (email: string) => {
      setDialog(null);
      setPanel(null);
      setTab("all");
      changeSearch(email);
    },
    showInstead: (setupID: string) => {
      setDialog(null);
      setPanel({ kind: "record", setupID });
    },
  };
}
