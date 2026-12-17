import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import {
  type ApprovalItem,
  reasonLine,
  shownFieldKeys,
  toApprovalItem,
} from "@/app/(platform)/copilot/components/ApprovalQueue/helpers";
import {
  CLAMP_CHARS,
  fieldKind,
  formattedText,
  humanize,
  isScheduleFormat,
  listText,
  scalarText,
} from "@/components/organisms/ApprovalFields/helpers";

export interface ApprovalField {
  key: string;
  label: string;
  text: string;
}

/** One held call as Home words it: its short facts ("To", "Subject") and
 *  its long text (an email's body), in the card's own field order. */
export interface ReadApproval {
  item: ApprovalItem;
  short: ApprovalField[];
  long: ApprovalField[];
  /** Why it asks, when the card says more than the mode. */
  note: string | null;
}

const SHORT_MAX = 80;

export function readApproval(review: PendingHumanReviewModel): ReadApproval {
  const item = toApprovalItem(review);
  const short: ApprovalField[] = [];
  const long: ApprovalField[] = [];
  for (const key of shownFieldKeys(item)) {
    const value = item.args[key];
    const kind = fieldKind(key, value);
    // A secret stays on the chat's card, behind its own reveal.
    if (kind === "secret" || kind === "json") continue;
    const text = valueText(item, key, value);
    if (!text) continue;
    const field = { key, label: fieldLabel(item, key), text };
    const isLong =
      kind === "long" ||
      kind === "code" ||
      text.includes("\n") ||
      text.length > SHORT_MAX;
    (isLong ? long : short).push(field);
  }
  const irreversible = item.subject.irreversible ? "This can't be undone." : "";
  const note = [reasonLine(item), irreversible].filter(Boolean).join(" ");
  return { item, short, long, note: note || null };
}

/** The headline as the chat's card says it: 'Post a message “Launch”'. */
export function headlineText(item: ApprovalItem) {
  const { ask, object } = item.headline;
  return object ? `${ask} “${object}”` : ask;
}

/** A long text in paragraphs, clamped like the chat's card clamps it. */
export function paragraphsOf(fields: ApprovalField[]) {
  return fields.flatMap((field) =>
    clamp(field.text)
      .split(/\n\s*\n/)
      .map((paragraph) => paragraph.trim())
      .filter(Boolean),
  );
}

function clamp(text: string) {
  const limit = CLAMP_CHARS * 4;
  return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
}

function fieldLabel(item: ApprovalItem, key: string) {
  return item.fields.find((field) => field.key === key)?.label ?? humanize(key);
}

function valueText(item: ApprovalItem, key: string, value: unknown) {
  const names = item.references
    .filter((ref) => ref.key === key && ref.name)
    .map((ref) => ref.name);
  if (names.length) return listText(names);
  const format = item.fields.find((field) => field.key === key)?.format;
  const formatted = formattedText(format, value);
  if (formatted) return formatted;
  // A schedule shows only in words.
  if (isScheduleFormat(format)) return null;
  if (Array.isArray(value)) return listText(value.map(scalarText));
  if (value !== null && typeof value === "object") return null;
  return scalarText(value).trim() || null;
}
