import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";

// What the history says about the charges it holds. A personal wallet's
// history has no view: its charges are all its owner's.
type View = NonNullable<TransactionHistoryView>;

const HEADINGS: Record<View, string> = {
  own: "Your charges",
  teams: "Charges in your teams",
  org: "Organization charges",
  billing: "Organization charges",
};

const DESCRIPTIONS: Record<View, string> = {
  own: "What your work in this organization has charged to its credits.",
  teams:
    "Charges for work in the teams you manage, and your own elsewhere in this organization.",
  org: "Every change to this organization's credits, with whose work each charge was and its team.",
  billing:
    "Every change to this organization's credits, with whose work each charge was and its team. What a charge was for is shown only to the person who ran it, their team's admins, and the owner and admins.",
};

const EMPTY: Record<View, { title: string; detail: string }> = {
  own: {
    title: "No charges yet.",
    detail: "Charges for your work in this organization will appear here.",
  },
  teams: {
    title: "No charges yet.",
    detail: "Charges for work in your teams, and your own, will appear here.",
  },
  org: {
    title: "No transactions yet.",
    detail: "Credits added and charges in this organization will appear here.",
  },
  billing: {
    title: "No transactions yet.",
    detail: "Credits added and charges in this organization will appear here.",
  },
};

export function historyHeading(view: TransactionHistoryView) {
  return view ? HEADINGS[view] : "Transaction history";
}

export function historyDescription(view: TransactionHistoryView) {
  return view
    ? DESCRIPTIONS[view]
    : "Changes to your automation credit balance.";
}

export function emptyHistory(view: TransactionHistoryView) {
  return view
    ? EMPTY[view]
    : {
        title: "No transactions yet.",
        detail: "Credit purchases and paid activity will appear here.",
      };
}
