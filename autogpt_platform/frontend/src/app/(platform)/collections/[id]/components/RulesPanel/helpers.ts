import { formatCents } from "@/app/(platform)/copilot/components/usageHelpers";
import type { CollectionRuleInfo } from "@/app/api/__generated__/models/collectionRuleInfo";
import {
  isStoredTime,
  timeText,
} from "../../../components/CollectionTable/times";

/** *zone*: the owner's, for a rule on a date field, whose value is a stored time. */
export function ruleSentence(rule: CollectionRuleInfo, zone: string | null) {
  const run = `run ${rule.workflow_name}`;
  if (rule.event === "row_added") return `When a row is added, ${run}`;
  if (rule.event === "field_changed")
    return `When ${rule.field} changes, ${run}`;
  if (rule.event === "date_reached")
    return `${daysFrom(rule.days ?? 0, rule.field ?? "")}, ${run}`;
  return `When ${rule.field} changes to ${valueText(rule.value, zone)}, ${run}`;
}

function daysFrom(days: number, field: string) {
  if (days === 0) return `On ${field}`;
  const count = Math.abs(days) === 1 ? "1 day" : `${Math.abs(days)} days`;
  return `${count} ${days < 0 ? "before" : "after"} ${field}`;
}

export function runsLine(rule: CollectionRuleInfo) {
  const ran = rule.runs_last_hour ?? 0;
  const times = ran === 1 ? "once" : `${ran} times`;
  return `Ran ${times} in the last hour · at most ${rule.hourly_cap} an hour and ${rule.daily_cap.toLocaleString("en-US")} a day`;
}

export function costLine(rule: CollectionRuleInfo) {
  const runs = rule.runs_last_30_days ?? 0;
  if (runs === 0) return "No runs in the last 30 days";
  const counted = runs === 1 ? "1 run" : `${runs.toLocaleString("en-US")} runs`;
  return `${formatCents(rule.cost_last_30_days_cents ?? 0)} in the last 30 days, over ${counted}`;
}

// The backend's MAX_RULE_MONTHLY_CAP_CENTS.
const MOST_CENTS = 1_000_000;

export function limitLine(rule: CollectionRuleInfo) {
  const cap = rule.monthly_cap_cents;
  if (cap == null) return "No monthly limit";
  return `Pauses at ${formatCents(cap)} over 30 days; runs already going still finish`;
}

export function centsFromDollars(text: string) {
  const cents = Math.round(Number(text) * 100);
  if (!text.trim() || !Number.isFinite(cents)) return null;
  return cents >= 1 && cents <= MOST_CENTS ? cents : null;
}

function valueText(value: unknown, zone: string | null) {
  // The API client turns a stored time into a Date; read it back as stored.
  const text =
    value instanceof Date
      ? value.toISOString().replace(".000Z", "Z")
      : String(value);
  return zone && isStoredTime(text) ? timeText(text, zone) : text;
}
