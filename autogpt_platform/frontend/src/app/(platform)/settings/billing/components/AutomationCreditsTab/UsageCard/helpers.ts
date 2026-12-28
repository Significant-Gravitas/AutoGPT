import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";

// Whose usage the card counts. It adds up the history, which in a team
// organization holds only the charges the reader's role covers: in the teams
// view, their teams' charges and all of their own.
const HEADINGS: Record<NonNullable<TransactionHistoryView>, string> = {
  own: "Your usage",
  teams: "Your and your teams' usage",
  org: "Organization usage",
  billing: "Organization usage",
};

export function usageHeading(view: TransactionHistoryView | undefined) {
  return view ? HEADINGS[view] : "Usage";
}
