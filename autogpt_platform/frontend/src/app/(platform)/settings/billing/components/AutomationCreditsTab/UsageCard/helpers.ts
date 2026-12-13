import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";

// Whose usage the card counts. It adds up the history, which in a team
// organization holds only the charges the reader's role covers.
const HEADINGS: Record<NonNullable<TransactionHistoryView>, string> = {
  own: "Your usage",
  teams: "Usage in your teams",
  org: "Organization usage",
  billing: "Organization usage",
};

export function usageHeading(view: TransactionHistoryView | undefined) {
  return view ? HEADINGS[view] : "Usage";
}
