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

function valueText(value: unknown, zone: string | null) {
  // The API client turns a stored time into a Date; read it back as stored.
  const text =
    value instanceof Date
      ? value.toISOString().replace(".000Z", "Z")
      : String(value);
  return zone && isStoredTime(text) ? timeText(text, zone) : text;
}
