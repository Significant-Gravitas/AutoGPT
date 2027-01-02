import type {
  ChatRule,
  PendingReview,
  ReviewAnswer,
  ReviewResult,
  RuleScope,
} from "@/lib/api/reviews";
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

export type CardStatus = "idle" | "approving" | "rejecting";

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

/** What the code a call runs does, in the words of a model that read it. */
export interface PlainWords {
  title: string;
  does: string;
  undo: string;
}

/** What a request with the words shows once opened: the inputs they speak for, and what goes with those. */
export interface Folded {
  fields: string[];
  lines: string[];
}

export interface ApprovalItem {
  reviewId: string;
  /** One request: its review id and which time it was asked. */
  key: string;
  toolName: string;
  args: Record<string, unknown>;
  fields: { key: string; label: string; format: string | null }[];
  clipped: string[];
  references: { key: string; id: string; name: string | null }[];
  /** How many ids each referenced argument held; the server names only the first few. */
  referenceTotals: Record<string, number>;
  subject: { kind: string; name: string; irreversible: boolean };
  reason: string;
  reasonKind: string;
  /** Lines under the reason: the check's note, and the files the call runs. */
  details: string[];
  /** Null for a call that runs no code, where nothing could say what it does, and from an older server. */
  plainWords: PlainWords | null;
  plainWordsMissing: boolean;
  folded: Folded;
  passage: string | null;
  unjudged: boolean;
  reader: string;
  spend: ApprovalSpend | null;
  chatRulesAllowed: ChatRule[];
  /** The main button is a yes for the rest of the chat, not for this one call. */
  approveCoversChat: boolean;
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
  const plainWords = toPlainWords(payload.plain_words);
  const folded = toFolded(payload.folded);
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
    // Without the words nothing would speak for what is folded, so it all stays in view.
    details: [...strings(payload.details), ...(plainWords ? [] : folded.lines)],
    plainWords,
    plainWordsMissing: !plainWords && !!(payload.plain_words || payload.plain_words_missing),
    folded: plainWords ? folded : { fields: [], lines: [] },
    passage: str(payload, "passage"),
    unjudged: payload.judged === false,
    reader: str(payload, "reader") ?? OTTO_NAME,
    spend: toSpend(payload.spend),
    chatRulesAllowed: asArray(payload.chat_rules_allowed).filter(
      (rule): rule is ChatRule => rule === "allow" || rule === "judge",
    ),
    approveCoversChat: payload.approve_covers_chat === true,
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
  if (item.reasonKind === "supervisor") return `Not sure this is safe: ${item.reason}`;
  if (item.reasonKind === "subject" || item.reasonKind === "rule") return item.reason;
  return null;
}

/** What a card calls the code it shows. */
export function codeName(item: ApprovalItem) {
  return typeof item.args.command === "string" ? "command" : "code";
}

/** The code as the request has it: the server cuts a long one short, and then sends only its start. */
export function codeBelow(item: ApprovalItem) {
  const isCut = codeKeys(item).some((key) => item.clipped.includes(key));
  return `${isCut ? "start of the" : "exact"} ${codeName(item)}`;
}

/** Where the code is. With no command and nothing folded, any input can have it. */
function codeKeys(item: ApprovalItem) {
  if (item.folded.fields.length > 0) return item.folded.fields;
  return codeName(item) === "command" ? ["command"] : Object.keys(item.args);
}

export function showCodeLabel(item: ApprovalItem) {
  const label = `Show the ${codeName(item)}`;
  const isShortened = item.folded.fields.some((key) => item.clipped.includes(key));
  return isShortened ? `${label} (shortened)` : label;
}

export function approveLabel(item: ApprovalItem) {
  if (isHeldRead(item)) return `Release to ${item.reader}`;
  return item.approveCoversChat ? "Approve for this chat" : "Approve";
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

/** What was pressed: a rule picked from the menu, or what the main button says. */
export function reviewAnswer(
  item: ApprovalItem,
  approved: boolean,
  picked?: ChatRule,
  pickedScope?: RuleScope,
): ReviewAnswer {
  const forTheChat = item.approveCoversChat && !picked;
  const rule = forTheChat ? "allow" : picked;
  const scope = forTheChat ? "chat" : pickedScope;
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
 * The inputs a card shows, in order, as label and readable value. A long list
 * is cut short unless `full`, for the sheet that shows the whole request.
 */
export function fieldRows(
  item: ApprovalItem,
  { full = false, without = [] }: { full?: boolean; without?: string[] } = {},
): FieldRow[] {
  if (isHeldRead(item)) return [];
  const hidden = [...item.headlineKeys, ...(item.preview?.covers ?? []), ...without];
  const present = [...new Set([...item.fields.map((f) => f.key), ...Object.keys(item.args)])].filter(
    (key) => !hidden.includes(key) && hasValue(item.args[key]),
  );
  const referenced = new Set(item.references.map((ref) => ref.key));
  const named = present.filter((key) => !isIdKey(key) || referenced.has(key));
  const keys = named.length > 0 || item.headline.object ? named : present;
  return keys.map((key) => ({
    key,
    label: item.fields.find((field) => field.key === key)?.label ?? humanize(key),
    value: valueText(item, key, full),
  }));
}

/** The inputs that the words speak for, in full. */
export function foldedRows(item: ApprovalItem) {
  const { fields } = item.folded;
  return fieldRows(item, {
    full: true,
    without: Object.keys(item.args).filter((key) => !fields.includes(key)),
  });
}

/** A line or two under the headline: the first inputs, or the cost. */
export function previewText(item: ApprovalItem) {
  const rows = fieldRows(item, { without: item.folded.fields }).slice(0, PREVIEW_FIELDS);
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

function valueText(item: ApprovalItem, key: string, full: boolean) {
  const value = item.args[key];
  const refs = item.references.filter((ref) => ref.key === key);
  if (refs.some((ref) => ref.name)) return referenceText(item, key, refs, full);
  const format = item.fields.find((field) => field.key === key)?.format;
  if (format === "seconds" && typeof value === "number" && value >= 0) return durationText(value);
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

// The server names only the first few ids. The card counts the rest; the full
// request lists every id it was sent, by name where it has one.
function referenceText(
  item: ApprovalItem,
  key: string,
  refs: ApprovalItem["references"],
  full: boolean,
) {
  const names = new Map(refs.map((ref) => [ref.id, ref.name ?? ref.id]));
  const value = item.args[key];
  const ids = Array.isArray(value) && value.every(isScalar) ? value.map(scalarText) : [];
  const labels =
    full && ids.length > refs.length
      ? ids.map((id) => names.get(id) ?? id)
      : refs.map((ref) => ref.name ?? ref.id);
  const total = Math.max(item.referenceTotals[key] ?? 0, ids.length, labels.length);
  return listText(labels, full, total);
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

function toPlainWords(raw: unknown): PlainWords | null {
  const words = asObject(raw) ?? {};
  const title = str(words, "title");
  const does = str(words, "does");
  const undo = str(words, "undo");
  return title && does && undo ? { title, does, undo } : null;
}

function toFolded(raw: unknown): Folded {
  const folded = asObject(raw) ?? {};
  return { fields: strings(folded.fields), lines: strings(folded.lines) };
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
