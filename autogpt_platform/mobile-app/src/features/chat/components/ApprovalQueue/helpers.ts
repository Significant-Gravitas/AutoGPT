import type {
  ChatRule,
  PendingReview,
  ReviewAnswer,
  ReviewResult,
  RuleScope,
} from "@/lib/api/reviews";
import { cadenceText } from "@/features/expertPanel/routineHelpers";
import { OTTO_NAME } from "@/lib/otto";

// Held calls in a chat; any other review belongs to a workflow run.
const GATE_PREFIX = "copilot-node-gate-";
// The server reuses a review id when the same call needs asking again; this
// tells the second request from the first.
const GENERATION = "held_generation";
const REDACTED = "[redacted]";
const LIST_MAX = 5;
const LIST_SHOWN = 3;
const PREVIEW_FIELDS = 2;
// As the server and the web word a supervisor's reason (backend
// gate/supervisor_words.py, the web's supervisorLine.ts).
const SAFE = "Not sure this is safe";
const GO_AHEAD = "Want me to go ahead?";
const CHECK_FIRST = "I want to check this with you before I go ahead.";

export type CardStatus = "idle" | "approving" | "rejecting";

/** What the supervisor's ask doubts: going beyond the request, or a risk. */
export type Doubt = "scope" | "risk";

export interface ApprovalSpend {
  estimate: number;
  spent: number;
  ceiling: number;
  unit: number;
}

export interface PreviewTable {
  name: string;
  description: string;
  fields: { name: string; kind: string; detail: string }[];
}

export interface ApprovalItem {
  reviewId: string;
  /** One request: its review id and which time it was asked. */
  key: string;
  toolName: string;
  args: Record<string, unknown>;
  fields: { key: string; label: string; format: string | null }[];
  /** The inputs the card shows, in order (the server's allowlist for the tool);
   *  null on a request stored before it, which shows every input. */
  shown: string[] | null;
  clipped: string[];
  references: { key: string; id: string; name: string | null }[];
  /** How many ids each referenced argument held; the server names only the first few. */
  referenceTotals: Record<string, number>;
  subject: { kind: string; name: string; irreversible: boolean };
  reason: string;
  reasonKind: string;
  /** Null on the model's own verdict and on a request stored before. */
  doubt: Doubt | null;
  /** Which supervisor judged ("llm", "jev+llm"); null when no model did. */
  decidedBy: string | null;
  passage: string | null;
  unjudged: boolean;
  reader: string;
  spend: ApprovalSpend | null;
  chatRulesAllowed: ChatRule[];
  headline: { ask: string; object: string | null };
  headlineKeys: string[];
  preview: { tables: PreviewTable[]; covers: string[] } | null;
}

export interface Receipt {
  item: ApprovalItem;
  outcome: "approved" | "rejected" | "elsewhere" | "unconfirmed";
  text: string;
}

export interface FieldRow {
  key: string;
  label: string;
  value: string;
}

export function isGateReview(review: PendingReview) {
  return review.node_exec_id.startsWith(GATE_PREFIX);
}

/** The chat's held calls, oldest first, as cards. */
export function queueItems(reviews: PendingReview[] | undefined) {
  return (reviews ?? [])
    .filter(isGateReview)
    .sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at))
    .map(toApprovalItem);
}

export function toApprovalItem(review: PendingReview): ApprovalItem {
  const payload = asObject(review.payload) ?? {};
  const toolName =
    str(payload, "tool") ?? (review.node_id ?? "").replace(GATE_PREFIX, "");
  const subject = asObject(payload.subject) ?? {};
  const headline = asObject(payload.headline) ?? {};
  const objectKey = str(headline, "object_key");
  const preview = toPreview(payload.preview);
  return {
    reviewId: review.node_exec_id,
    key: `${review.node_exec_id}@${str(payload, GENERATION) ?? review.created_at}`,
    toolName,
    args: asObject(payload.arguments) ?? {},
    fields: asArray(payload.fields)
      .map((field) => asObject(field) ?? {})
      .flatMap((field) => {
        const key = str(field, "key");
        return key ? [{ key, label: str(field, "label") ?? key, format: str(field, "format") }] : [];
      }),
    shown: Array.isArray(payload.shown) ? strings(payload.shown) : null,
    clipped: strings(payload.clipped),
    references: asArray(payload.references).flatMap((value) => {
      const ref = asObject(value) ?? {};
      const key = str(ref, "key");
      const id = str(ref, "id");
      return key && id ? [{ key, id, name: str(ref, "name") }] : [];
    }),
    referenceTotals: toTotals(payload.reference_totals),
    subject: {
      kind: str(subject, "kind") ?? "tool",
      name: str(subject, "name") ?? toolName,
      irreversible: subject.irreversible === true,
    },
    reason: str(payload, "reason") ?? "",
    reasonKind: str(payload, "reason_kind") ?? "mode",
    doubt: payload.doubt === "scope" || payload.doubt === "risk" ? payload.doubt : null,
    decidedBy: str(payload, "decided_by"),
    passage: str(payload, "passage"),
    unjudged: payload.judged === false,
    reader: str(payload, "reader") ?? OTTO_NAME,
    spend: toSpend(payload.spend),
    chatRulesAllowed: asArray(payload.chat_rules_allowed).filter(
      (rule): rule is ChatRule => rule === "allow" || rule === "judge",
    ),
    headline:
      subject.kind === "block" && !preview
        ? { ask: "Run", object: str(subject, "name") }
        : { ask: str(headline, "ask") ?? fallbackAsk(toolName), object: str(headline, "object") },
    headlineKeys: objectKey ? [objectKey] : [],
    preview,
  };
}

/** A card the server wrote no headline for still names its tool. */
export function fallbackAsk(toolName: string) {
  const words = toolName
    .replace(/^run_/, "")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/_/g, " ")
    .trim()
    .toLowerCase();
  return words ? `Run ${words}` : "Run a step";
}

/** A read held back because it carries instructions. */
export function isHeldRead(item: ApprovalItem) {
  return item.reasonKind === "content";
}

export function headlineText(item: ApprovalItem) {
  const { ask, object } = item.headline;
  return object ? `${ask} ${object}` : ask;
}

export function reasonLine(item: ApprovalItem): string | null {
  if (isHeldRead(item) && item.unjudged)
    return `${OTTO_NAME} could not check this, so he asks. ${item.reader} hasn't seen it.`;
  if (isHeldRead(item))
    return `It contains instructions aimed at ${item.reader}, so it was held back. ${item.reader} hasn't seen it.`;
  if (!item.reason) return null;
  if (item.reasonKind === "supervisor")
    return supervisorLine(item.reason, item.doubt, item.decidedBy);
  if (item.reasonKind === "subject" || item.reasonKind === "rule") return item.reason;
  return null;
}

/**
 * A doubt about scope is the expert's own question; a risk keeps "safe". The
 * model alone names no doubt and writes its reason for engineers, so the card
 * asks in a plain sentence of its own.
 */
export function supervisorLine(reason: string, doubt: Doubt | null, decidedBy: string | null) {
  if (doubt === "scope") {
    const sentence = asSentence(reason);
    return sentence.endsWith("?") ? sentence : `${sentence} ${GO_AHEAD}`;
  }
  if (doubt === "risk") return `${SAFE}. ${asSentence(reason)}`;
  if (decidedBy === "llm") return CHECK_FIRST;
  return `${SAFE}: ${reason}`;
}

function asSentence(text: string) {
  const capital = text.charAt(0).toUpperCase() + text.slice(1);
  return /[.!?]$/.test(capital) ? capital : `${capital}.`;
}

export function approveLabel(item: ApprovalItem) {
  return isHeldRead(item) ? `Release to ${item.reader}` : "Approve";
}

export function rejectLabel(item: ApprovalItem) {
  return isHeldRead(item) ? "Keep it out" : "Reject";
}

export function receiptText(item: ApprovalItem, approved: boolean) {
  if (isHeldRead(item)) return approved ? "Released" : "Kept out";
  return approved ? "Approved" : "Rejected";
}

export function answeredReceipt(item: ApprovalItem, approved: boolean): Receipt {
  return { item, outcome: approved ? "approved" : "rejected", text: receiptText(item, approved) };
}

export function elsewhereReceipt(item: ApprovalItem): Receipt {
  return { item, outcome: "elsewhere", text: "Answered elsewhere" };
}

/** Answered, but the server never confirmed which way: this phone's answer or another's. */
export function unconfirmedReceipt(item: ApprovalItem): Receipt {
  return { item, outcome: "unconfirmed", text: "Answered" };
}

/** Cards answered before this screen opened whose calls have not run yet. */
export function seededReceipts(reviews: PendingReview[] | undefined) {
  return (reviews ?? [])
    .filter(isGateReview)
    .map((review) => answeredReceipt(toApprovalItem(review), review.status === "APPROVED"));
}

/** Cards that left the server's list without an answer from this phone. */
export function goneElsewhere(
  previous: ApprovalItem[],
  current: ApprovalItem[],
  answeredHere: Set<string>,
) {
  const now = new Set(current.map((item) => item.key));
  return previous.filter((item) => !now.has(item.key) && !answeredHere.has(item.key));
}

export function reviewAnswer(
  item: ApprovalItem,
  approved: boolean,
  rule?: ChatRule,
  scope?: RuleScope,
): ReviewAnswer {
  return {
    node_exec_id: item.reviewId,
    approved,
    chat_rule: approved ? (rule ?? null) : null,
    ...(approved && rule && scope ? { chat_rule_scope: scope } : {}),
  };
}

export function isAccepted(result: ReviewResult) {
  return result.failed_count === 0;
}

/** False while the chat's other cards still wait for an answer. */
export function turnStarts(result: ReviewResult) {
  return !result.awaiting_other_cards;
}

/** The "don't ask again" rules a card offers; none for a held read or a spend. */
export function ruleOptions(item: ApprovalItem): ChatRule[] {
  return isHeldRead(item) || item.spend ? [] : item.chatRulesAllowed;
}

export const RULE_SCOPES: RuleScope[] = ["chat", "expert", "team"];

export function scopeLabel(scope: RuleScope, who: string) {
  if (scope === "chat") return "This chat";
  if (scope === "expert") return `${who}, every chat`;
  return "Every expert on my team";
}

export function ruleCopy(rule: ChatRule, scope: RuleScope, item: ApprovalItem, who: string) {
  const subject = item.subject.kind === "tool" ? `“${item.subject.name}”` : item.subject.name;
  if (rule === "allow") {
    const detail = {
      chat: `${who} won't ask again for this in this chat`,
      expert: `${who} won't ask again for this in any chat`,
      team: "No expert on your team will ask again for this",
    }[scope];
    return { title: `Approve ${subject} from now on`, detail };
  }
  const runs = {
    chat: "each time it runs in this chat",
    expert: `each time ${who} runs it, in any chat`,
    team: "each time any expert on your team runs it",
  }[scope];
  return {
    title: `Let ${OTTO_NAME} judge ${subject} from now on`,
    detail: `A check decides ${runs}, and asks you only when it isn't sure`,
  };
}

/**
 * The inputs a card shows, in order, as label and readable value: the ones the
 * server lists for the tool, or every input on a request stored before it did.
 * A schedule shows only in words. A long list is cut short unless `full`, for
 * the sheet that shows the whole request.
 */
export function fieldRows(item: ApprovalItem, { full = false } = {}): FieldRow[] {
  if (isHeldRead(item)) return [];
  const hidden = [...item.headlineKeys, ...(item.preview?.covers ?? [])];
  const keys = item.shown ? shownKeys(item, item.shown, hidden) : everyKey(item, hidden);
  return keys.flatMap((key) => {
    const value = valueText(item, key, full);
    if (value === null) return [];
    const label = item.fields.find((field) => field.key === key)?.label ?? humanize(key);
    return [{ key, label, value }];
  });
}

// An id shows only as a name it resolved to, never as itself.
function shownKeys(item: ApprovalItem, shown: string[], hidden: string[]) {
  const named = new Set(item.references.filter((ref) => ref.name).map((ref) => ref.key));
  return [...new Set(shown)].filter(
    (key) => !hidden.includes(key) && hasValue(item.args[key]) && (!isIdKey(key) || named.has(key)),
  );
}

function everyKey(item: ApprovalItem, hidden: string[]) {
  const present = [...new Set([...item.fields.map((f) => f.key), ...Object.keys(item.args)])].filter(
    (key) => !hidden.includes(key) && hasValue(item.args[key]),
  );
  const referenced = new Set(item.references.map((ref) => ref.key));
  const named = present.filter((key) => !isIdKey(key) || referenced.has(key));
  return named.length > 0 || item.headline.object ? named : present;
}

/** A line or two under the headline: the first inputs, or the cost. */
export function previewText(item: ApprovalItem) {
  const rows = fieldRows(item).slice(0, PREVIEW_FIELDS);
  if (rows.length > 0)
    return rows.map((row) => `${row.label}: ${row.value.replace(/\s+/g, " ").trim()}`).join(" · ");
  if (item.spend) return `This step costs about ${dollars(item.spend.estimate)}`;
  const tables = item.preview?.tables.filter((table) => table.name) ?? [];
  if (tables.length > 0) return `Changes ${tables.map((table) => table.name).join(", ")}`;
  return null;
}

export function dollars(microdollars: number) {
  return new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(
    microdollars / 1_000_000,
  );
}

export function fieldCount(count: number) {
  return count === 1 ? "1 field" : `${count} fields`;
}

// Null for a schedule these words cannot name: it is left out, never shown raw.
function valueText(item: ApprovalItem, key: string, full: boolean): string | null {
  const value = item.args[key];
  const refs = item.references.filter((ref) => ref.key === key);
  if (refs.some((ref) => ref.name)) return referenceText(item, key, refs, full);
  const format = item.fields.find((field) => field.key === key)?.format;
  if (format === "seconds")
    return typeof value === "number" && value >= 0 ? durationText(value) : null;
  if (format === "cron") return cronText(value);
  if (value === REDACTED) return "Hidden";
  if (Array.isArray(value)) {
    return value.every(isScalar)
      ? listText(value.map(scalarText), full)
      : JSON.stringify(value, null, 2);
  }
  if (value && typeof value === "object") {
    const entries = Object.entries(value);
    return entries.every(([, v]) => isScalar(v))
      ? entries.map(([k, v]) => `${humanize(k)}: ${scalarText(v)}`).join(", ")
      : JSON.stringify(value, null, 2);
  }
  const text = scalarText(value);
  return item.clipped.includes(key) ? `${text}…` : text;
}

// The server names only the first few ids. An id shows only as the name it
// resolved to; the rest, named or not, are counted.
function referenceText(
  item: ApprovalItem,
  key: string,
  refs: ApprovalItem["references"],
  full: boolean,
) {
  const value = item.args[key];
  const ids = Array.isArray(value) && value.every(isScalar) ? value.map(scalarText) : [];
  const labels = refs.flatMap((ref) => (ref.name ? [ref.name] : []));
  const total = Math.max(item.referenceTotals[key] ?? 0, ids.length, refs.length);
  return listText(labels, full, total);
}

// A cron in words, as the expert panel words a routine's; a shape those words
// cannot name reads "On a custom schedule".
function cronText(value: unknown) {
  const crons = (Array.isArray(value) ? value : [value]).filter(
    (cron): cron is string => typeof cron === "string" && cron.trim() !== "",
  );
  return crons.length > 0 ? cadenceText({ crons, run_at: null }) : null;
}

function listText(values: string[], full: boolean, total = values.length) {
  const shown = full || total <= LIST_MAX ? values : values.slice(0, LIST_SHOWN);
  const more = total - shown.length;
  return more > 0 ? `${shown.join(", ")} +${more} more` : shown.join(", ");
}

const UNITS = [
  ["day", 86_400],
  ["hour", 3_600],
  ["minute", 60],
  ["second", 1],
] as const;

// The two largest units, the smaller one rounded: 183420 is "2 days 3 hours".
function durationText(seconds: number) {
  const at = UNITS.findIndex(([, size]) => seconds >= size);
  if (at === -1 || at === UNITS.length - 1) return unitText(Math.round(seconds), "second");
  const [big, bigSize] = UNITS[at];
  const [small, smallSize] = UNITS[at + 1];
  const total = Math.round(seconds / smallSize);
  const perBig = bigSize / smallSize;
  const rest = total % perBig;
  const head = unitText(Math.floor(total / perBig), big);
  return rest ? `${head} ${unitText(rest, small)}` : head;
}

function unitText(count: number, unit: string) {
  return `${count} ${unit}${count === 1 ? "" : "s"}`;
}

function isIdKey(key: string) {
  return /(^|_)ids?$/.test(key);
}

function humanize(key: string) {
  const words = key
    .replace(/_/g, " ")
    .replace(/([a-z])([A-Z])/g, (_, a: string, b: string) => `${a} ${b.toLowerCase()}`)
    .trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function hasValue(value: unknown) {
  if (value === null || value === undefined || value === "" || value === false) return false;
  if (Array.isArray(value)) return value.length > 0;
  if (typeof value === "object") return Object.keys(value).length > 0;
  return true;
}

function isScalar(value: unknown) {
  return value === null || ["string", "number", "boolean"].includes(typeof value);
}

function scalarText(value: unknown) {
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return String(value);
}

function toPreview(raw: unknown) {
  const preview = asObject(raw);
  if (!preview) return null;
  return {
    tables: asArray(preview.tables).map((value) => {
      const table = asObject(value) ?? {};
      return {
        name: str(table, "name") ?? "",
        description: str(table, "description") ?? "",
        fields: asArray(table.fields).map((f) => {
          const field = asObject(f) ?? {};
          return {
            name: str(field, "name") ?? "",
            kind: str(field, "kind") ?? "",
            detail: str(field, "detail") ?? "",
          };
        }),
      };
    }),
    covers: strings(preview.covers),
  };
}

function toSpend(raw: unknown): ApprovalSpend | null {
  const spend = asObject(raw);
  if (!spend) return null;
  const { estimate, spent, ceiling, unit } = spend;
  if (
    typeof estimate !== "number" ||
    typeof spent !== "number" ||
    typeof ceiling !== "number" ||
    typeof unit !== "number"
  )
    return null;
  return { estimate, spent, ceiling, unit };
}

function asObject(value: unknown): Record<string, unknown> | null {
  let parsed = value;
  if (typeof value === "string") {
    try {
      parsed = JSON.parse(value);
    } catch {
      return null;
    }
  }
  return parsed && typeof parsed === "object" && !Array.isArray(parsed)
    ? (parsed as Record<string, unknown>)
    : null;
}

function toTotals(raw: unknown): Record<string, number> {
  return Object.fromEntries(
    Object.entries(asObject(raw) ?? {}).filter(
      (entry): entry is [string, number] => typeof entry[1] === "number",
    ),
  );
}

function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function strings(value: unknown) {
  return asArray(value).filter((item): item is string => typeof item === "string");
}

function str(record: Record<string, unknown>, key: string) {
  const value = record[key];
  return typeof value === "string" && value.length > 0 ? value : null;
}
