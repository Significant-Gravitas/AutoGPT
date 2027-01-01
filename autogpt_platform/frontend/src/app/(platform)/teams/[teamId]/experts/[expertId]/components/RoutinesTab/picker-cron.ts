import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";

import { listDays } from "../../routine-times";

/** When a routine repeats, as the time picker writes it. Null for what the picker
 *  can't show: it has one time, minutes in steps of five, and the reader's own
 *  time zone. */
export function toPickerCron(
  { crons, timezone }: Pick<TeamExpertRoutine, "crons" | "timezone">,
  readerTimeZone: string,
) {
  if (crons.length !== 1 || timezone !== readerTimeZone) return null;
  const [minute, hour, dayOfMonth, month, dayOfWeek] = crons[0]
    .trim()
    .split(/\s+/);
  const isTime = /^\d+$/.test(minute) && /^\d+$/.test(hour);
  if (!isTime || Number(minute) % 5 !== 0 || month !== "*") return null;
  const time = `${Number(minute)} ${Number(hour)}`;
  if (dayOfWeek === "*") {
    return /^(\*|\d+)$/.test(dayOfMonth) ? `${time} ${dayOfMonth} * *` : null;
  }
  const days = dayOfMonth === "*" ? listDays(dayOfWeek) : null;
  if (!days) return null;
  return days.size === 7
    ? `${time} * * *`
    : `${time} * * ${[...days].toSorted().join(",")}`;
}
