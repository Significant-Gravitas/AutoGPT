import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { needsStaff } from "../CustomerSetups/states";

export const ROWS_AT_A_TIME = 25;

export const TABS = [
  { id: "all", label: "All", nothing: "No team customers yet." },
  { id: "needs-you", label: "Needs you", nothing: "Nothing needs you." },
  { id: "waiting", label: "Waiting", nothing: "Nobody is waiting." },
  {
    id: "no-plan",
    label: "No plan",
    nothing: "No account is on without a plan.",
  },
] as const;

export type TabID = (typeof TABS)[number]["id"];
/** The tabs that hold setups. */
export type SetupTabID = Exclude<TabID, "no-plan">;

export function isTabID(value: string): value is TabID {
  return TABS.some((tab) => tab.id === value);
}

/** The rows of each tab, each in the order it is worked through. */
export function sortIntoTabs(
  setups: PendingCustomerSetup[],
): Record<SetupTabID, PendingCustomerSetup[]> {
  const stuck = setups.filter(needsStaff).sort(byNewest);
  const waiting = setups.filter((setup) => !needsStaff(setup));
  return {
    all: [...stuck, ...[...waiting].sort(byLastDay)],
    "needs-you": stuck,
    waiting: [...waiting].sort((one, other) => byNewest(other, one)),
  };
}

function byNewest(one: PendingCustomerSetup, other: PendingCustomerSetup) {
  return toTime(other.created_at) - toTime(one.created_at);
}

// The soonest first; one with no last day comes after all of them.
function byLastDay(one: PendingCustomerSetup, other: PendingCustomerSetup) {
  if (one.ends_at && other.ends_at) {
    return toTime(one.ends_at) - toTime(other.ends_at);
  }
  return Number(!one.ends_at) - Number(!other.ends_at);
}

function toTime(value: Date | string) {
  return new Date(value).getTime();
}

export function matchesSearch(search: string, ...texts: (string | null)[]) {
  const term = search.trim().toLowerCase();
  return texts.some((text) => text?.toLowerCase().includes(term));
}

export function putFirst(setups: PendingCustomerSetup[], id?: string) {
  const first = setups.filter((setup) => setup.id === id);
  return first.length > 0
    ? [...first, ...setups.filter((setup) => setup.id !== id)]
    : setups;
}
