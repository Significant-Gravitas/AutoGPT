import type { ApprovalPart } from "@/app/api/__generated__/models/approvalPart";
import type {
  HomeTaskApprovalGroup,
  HomeTaskApprovalPart,
  HomeTaskFact,
  HomeTaskPreviewSection,
  HomeTaskWork,
} from "../HomeTasks/types";
import {
  type ApprovalField,
  headlineText,
  paragraphsOf,
  readApproval,
  type ReadApproval,
} from "./approvalFields";
import { approvalWords } from "./approvalWords";

const FACTS_SHOWN = 4;
// A part of a task, which another chat of the Expert's runs.
const SUB_WORK = "run_sub_session";

interface ReadPart {
  part: ApprovalPart;
  read: ReadApproval | null;
}

/** An approvals card's group, the facts every part shares, and for a single
 *  approval the thing being approved beside it. */
export function toApprovalsView(parts: ApprovalPart[], expertName: string) {
  const read: ReadPart[] = parts.map((part) => ({
    part,
    read: part.review ? readApproval(part.review) : null,
  }));
  const words = approvalWords(read[0]?.read?.item ?? null);
  const verbLower = words.verb.toLowerCase();
  const varying = varyingKeys(read);
  const rows = numberRepeats(
    read.map((entry, index) => toPart(entry, varying, index)),
  );
  const pick = rows.some((row) => row.preview) ? " Pick one to read it." : "";
  const group: HomeTaskApprovalGroup = {
    ...words,
    parts: rows,
    listTitle: `${read.length} ${read.length === 1 ? words.noun.one : words.noun.many} to ${verbLower}`,
    note:
      read.length > 1
        ? `Untick any you don't want ${words.pastVerb}.${pick}`
        : undefined,
  };
  const single = read.length === 1 ? read[0].read : null;
  const facts = single
    ? single.short.map(toFact).slice(0, FACTS_SHOWN)
    : sharedFacts(read, varying);
  const preview =
    single && single.long.length ? previewOf(read[0].part, single) : undefined;
  const work: HomeTaskWork | null = preview
    ? {
        kind: "preview",
        sections: [
          { title: `What ${expertName} will ${verbLower}`, ...preview },
        ],
      }
    : null;
  return { group, facts, work, note: read[0]?.read?.note ?? null };
}

function toFact(field: ApprovalField): HomeTaskFact {
  return { label: field.label, value: field.text };
}

/** The node exec id a part answers through POST /api/review/action. */
export function reviewIdOf(part: ApprovalPart) {
  return part.review?.node_exec_id ?? part.review_id;
}

function toPart(
  { part, read }: ReadPart,
  varying: Set<string>,
  index: number,
): HomeTaskApprovalPart {
  if (read?.item.toolName === SUB_WORK) return subWorkPart(part, read, index);
  const telling = read?.short.filter((field) => varying.has(field.key)) ?? [];
  const title =
    telling[0]?.text ||
    read?.item.headline.object ||
    part.headline ||
    `Item ${index + 1}`;
  // What every part shares is in the card's facts, so a row's second line
  // is the next thing that differs, else how its text opens.
  const opening = read ? paragraphsOf(read.long)[0] : undefined;
  return {
    id: part.review_id,
    title,
    subtitle: telling[1]?.text ?? opening,
    preview: previewOf(part, read),
  };
}

/** A part of the task is named by its title, and opens to the summary its
 *  Expert wrote for the customer; with none, its row is the title alone. */
function subWorkPart(
  part: ApprovalPart,
  read: ReadApproval,
  index: number,
): HomeTaskApprovalPart {
  const summary = [...read.short, ...read.long].filter(
    (field) => field.key === "summary",
  );
  return {
    id: part.review_id,
    title: read.item.headline.object || part.headline || `Item ${index + 1}`,
    preview: summary.length
      ? { meta: headlineText(read.item), paragraphs: paragraphsOf(summary) }
      : undefined,
  };
}

/** Parts no field tells apart are numbered, so each row can be named. */
function numberRepeats(parts: HomeTaskApprovalPart[]) {
  const counts = new Map<string, number>();
  parts.forEach((part) =>
    counts.set(part.title, (counts.get(part.title) ?? 0) + 1),
  );
  return parts.map((part, index) =>
    (counts.get(part.title) ?? 0) > 1
      ? { ...part, title: `${part.title} (${index + 1})` }
      : part,
  );
}

function previewOf(
  part: ApprovalPart,
  read: ReadApproval | null,
): HomeTaskPreviewSection | undefined {
  if (!read)
    return { paragraphs: [part.headline || "Open the chat to read it."] };
  const lines = read.short.map((field) => `${field.label}: ${field.text}`);
  const body = paragraphsOf(read.long);
  if (!lines.length && !body.length) return undefined;
  return body.length
    ? { meta: lines.join(" · ") || headlineText(read.item), paragraphs: body }
    : { meta: headlineText(read.item), paragraphs: lines };
}

/** Short fields whose value differs between parts: what tells them apart. */
function varyingKeys(read: ReadPart[]) {
  const values = new Map<string, Set<string>>();
  for (const { read: entry } of read) {
    for (const field of entry?.short ?? []) {
      const seen = values.get(field.key) ?? new Set<string>();
      seen.add(field.text);
      values.set(field.key, seen);
    }
  }
  return new Set(
    [...values.entries()]
      .filter(([, texts]) => texts.size > 1)
      .map(([key]) => key),
  );
}

function sharedFacts(read: ReadPart[], varying: Set<string>): HomeTaskFact[] {
  const first = read[0]?.read;
  if (!first) return [];
  const shared = first.short.filter(
    (field) =>
      !varying.has(field.key) &&
      read.every(({ read: entry }) =>
        entry?.short.some(
          (other) => other.key === field.key && other.text === field.text,
        ),
      ),
  );
  return shared.slice(0, FACTS_SHOWN).map(toFact);
}
