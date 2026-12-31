import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { COPILOT_GATE_NODE_PREFIX } from "@/components/organisms/PendingReviewsList/helpers";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import {
  type Fact,
  type FieldSpec,
  isIdKey,
  type Reference,
  visibleKeys,
} from "@/components/organisms/ApprovalFields/helpers";
import { beautifyString } from "@/lib/utils";
import { asObject, str } from "../ToolChain/resultHelpers";

export type ReasonKind =
  | "mode"
  | "subject"
  | "supervisor"
  | "rule"
  | "content"
  | "spend";

// Microdollars, as the server sends them.
export interface ApprovalSpend {
  estimate: number;
  spent: number;
  ceiling: number;
  unit: number;
}

export interface PreviewTable {
  name: string;
  description: string;
  // `detail`: the field's note and any setting its kind doesn't say.
  fields: { name: string; kind: string; detail: string }[];
}

// What a step will add to or change in a connected account, in the user's words.
export interface ChangePreview {
  tables: PreviewTable[];
  // The arguments it already shows, which the card does not list again.
  covers: string[];
}

export type ChatRule = "allow" | "judge";
export type RuleScope = "chat" | "expert" | "team";

export interface ApprovalItem {
  reviewId: string;
  // Which list the answer refreshes: a chat's queue, or a run's.
  scope: Pick<
    PendingHumanReviewModel,
    | "node_exec_id"
    | "graph_exec_id"
    | "session_id"
    | "organization_id"
    | "team_id"
  >;
  toolName: string;
  toolCallId: string;
  args: Record<string, unknown>;
  fields: FieldSpec[];
  references: Reference[];
  // Ids per argument before the server clipped it.
  referenceTotals: Record<string, number>;
  clipped: string[];
  subject: { kind: string; key: string; name: string; irreversible: boolean };
  blockId: string | null;
  reason: string;
  reasonKind: ReasonKind;
  // Lines under the reason: the check's note, and the files the call runs.
  details: string[];
  mode: string | null;
  // What a held read's card quotes: the flagged passage, or else what was flagged.
  passage: string | null;
  // False when the check flagged the read but could not point to a passage.
  quoted: boolean;
  // Over the task's spend ceiling: what this step costs and what approving adds.
  spend: ApprovalSpend | null;
  // A held read the check could not assess, so it names no passage.
  unjudged: boolean;
  // Who a held read's bytes reach: the chat's Expert, or Otto.
  reader: string;
  chatRulesAllowed: ChatRule[];
  // The main button is a yes for the rest of the chat, not for this one call.
  approveCoversChat: boolean;
  headline: { ask: string; object: string | null };
  // The argument the headline already names.
  headlineKeys: string[];
  // Rows written before previews existed have none, and keep their fields.
  preview: ChangePreview | null;
}

export function isGateReview(review: PendingHumanReviewModel) {
  return review.node_exec_id.startsWith(COPILOT_GATE_NODE_PREFIX);
}

export function toApprovalItem(review: PendingHumanReviewModel): ApprovalItem {
  const payload = asObject(review.payload) ?? {};
  const toolName =
    str(payload, "tool") ??
    (review.node_id ?? "").replace(COPILOT_GATE_NODE_PREFIX, "");
  const subject = asObject(payload.subject) ?? {};
  const headline = asObject(payload.headline) ?? {};
  const objectKey = str(headline, "object_key");
  const preview = toPreview(payload.preview);
  return {
    reviewId: review.node_exec_id,
    scope: {
      node_exec_id: review.node_exec_id,
      organization_id: review.organization_id,
      team_id: review.team_id,
      graph_exec_id: review.graph_exec_id,
      session_id: review.session_id,
    },
    toolName,
    toolCallId: str(payload, "tool_call_id") ?? "",
    ...cardArguments(payload),
    references: asArray(payload.references).flatMap(toReference),
    referenceTotals: toTotals(payload.reference_totals),
    subject: {
      kind: str(subject, "kind") ?? "tool",
      key: str(subject, "key") ?? toolName,
      name: str(subject, "name") ?? toolName,
      irreversible: subject.irreversible === true,
    },
    blockId: str(subject, "block_id"),
    reason: str(payload, "reason") ?? "",
    reasonKind: (str(payload, "reason_kind") as ReasonKind | null) ?? "mode",
    details: asArray(payload.details).filter(
      (line): line is string => typeof line === "string",
    ),
    mode: str(payload, "mode"),
    passage: str(payload, "passage", "excerpt"),
    quoted: !!str(payload, "passage"),
    spend: toSpend(payload.spend),
    unjudged: payload.judged === false,
    reader: str(payload, "reader") ?? AUTOPILOT_NAME,
    chatRulesAllowed: asArray(payload.chat_rules_allowed).filter(
      (r): r is ChatRule => r === "allow" || r === "judge",
    ),
    approveCoversChat: payload.approve_covers_chat === true,
    headline:
      subject.kind === "block" && !preview
        ? { ask: "Run", object: str(subject, "name") }
        : {
            ask: str(headline, "ask") ?? fallbackAsk(toolName),
            object: str(headline, "object"),
          },
    headlineKeys: objectKey ? [objectKey] : [],
    preview,
  };
}

export function toPreview(raw: unknown): ChangePreview | null {
  const preview = asObject(raw);
  if (!preview) return null;
  return {
    tables: asArray(preview.tables).map((t) => {
      const table = asObject(t) ?? {};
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
    covers: asArray(preview.covers).filter(
      (key): key is string => typeof key === "string",
    ),
  };
}

// The card's arguments as the server built them, on the review and on its late result.
export function cardArguments(payload: Record<string, unknown>) {
  return {
    args: asObject(payload.arguments) ?? {},
    fields: asArray(payload.fields)
      .map((f) => asObject(f) ?? {})
      .filter((f) => str(f, "key"))
      .map((f) => ({
        key: String(f.key),
        label: str(f, "label") ?? String(f.key),
        format: str(f, "format"),
      })),
    clipped: asArray(payload.clipped).filter(
      (k): k is string => typeof k === "string",
    ),
  };
}

// A rule on a bare tool covers every call of it, so it is named as an action.
export function ruleSubjectName(subject: ApprovalItem["subject"]) {
  return subject.kind === "tool" ? `“${subject.name}”` : subject.name;
}

// A row the server wrote no headline for still names its tool.
export function fallbackAsk(toolName: string) {
  return `Run ${beautifyString(toolName.replace(/^run_/, "")).toLowerCase()}`;
}

export function approvalCardId(reviewId: string) {
  return `approval-${reviewId.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
}

// A read held for carrying instructions: releasing it hands the bytes to the model.
export function isHeldRead(item: ApprovalItem) {
  return item.reasonKind === "content";
}

// Said once in the queue header; per card only a reason about this call.
export function reasonLine(item: ApprovalItem): string | null {
  if (isHeldRead(item) && item.unjudged)
    return `${AUTOPILOT_NAME} could not check this, so he asks. ${item.reader} hasn't seen it.`;
  if (isHeldRead(item) && !item.quoted)
    return `A check flagged this, but couldn't point to an instruction in it. ${item.reader} hasn't seen it.`;
  if (isHeldRead(item))
    return `It contains instructions aimed at ${item.reader}, so it was held back. ${item.reader} hasn't seen it.`;
  if (!item.reason) return null;
  if (item.reasonKind === "supervisor")
    return `Not sure this is safe: ${item.reason}`;
  if (item.reasonKind === "subject" || item.reasonKind === "rule")
    return item.reason;
  return null;
}

// A held read is untrusted, so its markdown is reduced to plain lines and never
// rendered: a link in it cannot be followed, an image cannot fetch.
export function passageLines(passage: string) {
  return passage.split("\n").flatMap((raw) => {
    const heading = HEADING.test(raw);
    const text = raw
      .replace(HEADING, "")
      .replace(IMAGE, (_, alt: string) => wordsOf(alt))
      .replace(LINK, (_, label: string) => wordsOf(label))
      .replace(BULLET, "$1• ")
      .trimEnd();
    return WORD.test(text) ? [{ text, heading }] : [];
  });
}

const HEADING = /^\s{0,3}#{1,6}(?:\s+|$)/;
const IMAGE = /!\[([^\]]*)\]\([^)]*\)/g;
const LINK = /\[([^\]]*)\]\([^)]*\)/g;
const BULLET = /^(\s*)[*+-]\s+/;
const WORD = /[\p{L}\p{N}]/u;

function wordsOf(label: string) {
  return WORD.test(label) ? label.trim() : "";
}

// Home and an expert's page say a held call's reason in its card's words.
export function attentionReason(
  review: PendingHumanReviewModel | null | undefined,
) {
  if (!review || !isGateReview(review)) return null;
  const item = toApprovalItem(review);
  return {
    line: reasonLine(item),
    passage: isHeldRead(item) ? item.passage : null,
  };
}

export function modeLabel(mode: string | null) {
  if (mode === "ask_first") return "Ask First";
  if (mode === "unsupervised") return "Unsupervised";
  if (mode === "auto") return "Auto";
  return null;
}

export function modeLine(mode: string | null) {
  if (mode === "ask_first")
    return `Ask First is on, so ${AUTOPILOT_NAME} asks before he changes anything outside his workspace.`;
  return `${AUTOPILOT_NAME} asks before anything that reaches outside the platform.`;
}

export function shownFieldKeys(item: ApprovalItem) {
  // The headline names what was read; its arguments say nothing more.
  if (isHeldRead(item)) return [];
  return visibleKeys({
    keys: [...item.fields.map((f) => f.key), ...Object.keys(item.args)],
    values: item.args,
    hiddenKeys: hiddenFieldKeys(item),
    idsWhenAlone: !item.headline.object,
    references: item.references,
  });
}

// The headline's object and whatever the preview already shows.
export function hiddenFieldKeys(item: ApprovalItem) {
  return [...item.headlineKeys, ...(item.preview?.covers ?? [])];
}

// Nothing to read beyond the headline, so a compact line may answer it in place.
export function isBare(item: ApprovalItem) {
  return (
    shownFieldKeys(item).length === 0 &&
    !item.preview?.tables.length &&
    !reasonLine(item) &&
    !item.subject.irreversible &&
    !item.spend
  );
}

export const MAX_APPROVE_ALL = 5;

export function canApproveAll(items: ApprovalItem[], compact: boolean) {
  if (items.length < 2 || items.length > MAX_APPROVE_ALL) return false;
  const { subject, approveCoversChat } = items[0];
  return items.every(
    (item) =>
      item.subject.key === subject.key &&
      // One button says one thing, so its yes is the same for every card.
      item.approveCoversChat === approveCoversChat &&
      !item.subject.irreversible &&
      !isHeldRead(item) &&
      !item.spend &&
      !isIdOnly(item) &&
      (!compact || isBare(item)),
  );
}

export function approveLabel(item: ApprovalItem) {
  return item.approveCoversChat ? "Approve for this chat" : "Approve";
}

export function approveAllLabel(items: ApprovalItem[]) {
  const label =
    items.length === 2 ? "Approve both" : `Approve all ${items.length}`;
  return items[0]?.approveCoversChat ? `${label} for this chat` : label;
}

// An answer sends what was pressed: the rule picked from the menu, or what the
// main button says, so a yes never covers more than the person was told.
export function reviewAnswer(
  item: ApprovalItem,
  approved: boolean,
  picked?: ChatRule,
  pickedScope?: RuleScope,
) {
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

// Told apart only by ids, so a set of them cannot be approved as one.
function isIdOnly(item: ApprovalItem) {
  const keys = shownFieldKeys(item);
  return !item.headline.object && keys.length > 0 && keys.every(isIdKey);
}

function toReference(value: unknown): Reference[] {
  const ref = asObject(value) ?? {};
  const key = str(ref, "key");
  const id = str(ref, "id");
  if (!key || !id) return [];
  const name = str(ref, "name");
  return [
    {
      key,
      id,
      entity: str(ref, "entity") ?? "",
      name,
      // A link is only ever built for an id that resolved.
      href: name ? safeHref(str(ref, "href")) : null,
      kind: name ? str(ref, "kind") : null,
      description: name ? str(ref, "description") : null,
      meta: name ? asArray(ref.meta).flatMap(toFact) : [],
      avatarURL: name ? str(ref, "avatar_url") : null,
      avatarColor: name ? str(ref, "avatar_color") : null,
      skills: name
        ? asArray(ref.skills).filter((s): s is string => typeof s === "string")
        : [],
      summary: name ? str(ref, "summary") : null,
    },
  ];
}

function toFact(value: unknown): Fact[] {
  const fact = asObject(value) ?? {};
  const text = str(fact, "text");
  if (!text) return [];
  return [
    {
      text,
      cron: str(fact, "cron"),
      label: str(fact, "label"),
      at: str(fact, "at"),
    },
  ];
}

// Only an in-app path: the payload is stored data, never a place to send the user.
// Browsers read a leading /\ as //, a protocol-relative jump off the site.
export function safeHref(href: string | null) {
  return href && /^\/[^/\\]/.test(href) ? href : null;
}

function toTotals(value: unknown): Record<string, number> {
  return Object.fromEntries(
    Object.entries(asObject(value) ?? {}).filter(
      (entry): entry is [string, number] => typeof entry[1] === "number",
    ),
  );
}

function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function toSpend(raw: unknown): ApprovalSpend | null {
  const spend = asObject(raw);
  if (!spend) return null;
  const { estimate, spent, ceiling, unit } = spend;
  if (![estimate, spent, ceiling, unit].every((n) => typeof n === "number"))
    return null;
  return { estimate, spent, ceiling, unit } as ApprovalSpend;
}
