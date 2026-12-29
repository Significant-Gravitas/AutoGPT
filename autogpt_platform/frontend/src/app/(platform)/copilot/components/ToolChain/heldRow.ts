import type {
  HeldCard,
  HeldOutcome,
} from "../ChatMessagesContainer/heldCallRows";
import type { HeldAnswer } from "../ApprovalQueue/heldAnswersStore";
import { COPILOT_GATE_NODE_PREFIX } from "@/components/organisms/PendingReviewsList/helpers";
import { fallbackAsk } from "../ApprovalQueue/helpers";
import { capabilityTargetRow } from "./capabilityRow";
import type { ChainRow } from "./helpers";
import { asObject, str } from "./resultHelpers";
import { getCatalogLabel } from "./toolCatalog";
import type { ExpertsLabels } from "@/services/experts/experts-label";

export type HeldState =
  | "waiting"
  | "approved"
  | "rejected"
  | "expired"
  | "closed"
  | "unknown"
  | "not-run"
  | "stopped";

export interface HeldRowInfo {
  state: HeldState;
  reviewId: string | null;
  // A read held for carrying instructions, not an action held for approval.
  read?: boolean;
  // What a settled action was asked to do; a read's card shows no arguments either.
  card?: HeldCard;
  // The server's code for why a check stopped the call, with no card to answer.
  stopped?: string;
}

// A held call's row names the action while it waits, then what became of it.
export function applyHeldOutcome(
  row: ChainRow,
  outcomes: ReadonlyMap<string, HeldOutcome>,
  answers: Readonly<Record<string, HeldAnswer>> = {},
  labels?: ExpertsLabels,
): ChainRow {
  const data = asObject(row.output);
  if (!row.tool || data?.type !== "approval_required") return row;
  const reviewId = str(data, "review_id");
  const tool = heldToolName(data, row.tool);
  const ask = heldAskText(data, tool);
  const read = isHeldReadId(reviewId);
  const didnt = read ? ask : `Didn't ${lowerFirst(ask)}`;
  const stopped = str(data, "stopped");
  if (stopped) {
    const settled = settle(row, didnt, "stopped", null);
    const card = stoppedCommand(row);
    return { ...settled, held: { state: "stopped", reviewId, stopped, card } };
  }
  if (!reviewId) {
    return settle(
      row,
      `Couldn't ask about ${lowerFirst(ask)}`,
      "not-run",
      reviewId,
    );
  }
  const outcome = outcomes.get(row.key);
  // Answered here and not yet run: the tag flips now, the result lands later.
  const answer = outcome ? undefined : answers[reviewId];
  if (answer === "rejected") return settle(row, didnt, answer, reviewId, read);
  // Approved but not run: nothing to show until its result lands.
  if (answer === "approved") {
    return { ...settle(row, ask, answer, reviewId, read), output: undefined };
  }
  if (!outcome) {
    return {
      ...withoutFullText(row),
      text: ask,
      requiresAction: true,
      held: { state: "waiting", reviewId, read },
    };
  }
  // It may have run; claim neither success nor a refusal.
  if (outcome.outcome === "unknown") {
    return settle(row, ask, "unknown", reviewId, read, outcome.card);
  }
  if (outcome.outcome !== "approved") {
    return settle(row, didnt, outcome.outcome, reviewId, read, outcome.card);
  }
  const result = asObject(outcome.output);
  const label = getCatalogLabel(tool, row.input, "done", { labels });
  const done = label?.text ?? ask;
  const doneInFull = label?.fullText && { fullText: label.fullText };
  // It ran and failed: the normal error row, still marked as approved.
  if (result?.type === "error") {
    return {
      ...settle(row, done, "approved", reviewId, read, outcome.card),
      ...doneInFull,
      state: "error",
      detail: str(result, "message", "error") ?? undefined,
      output: outcome.output,
    };
  }
  return {
    ...settle(row, done, "approved", reviewId, read, outcome.card),
    ...doneInFull,
    output: outcome.output,
  };
}

// The shell's card prints the command itself, run or not, so it needs no card copy.
export function heldShowsOwnCall(row: ChainRow) {
  return (
    row.held?.state === "approved" &&
    capabilityTargetRow(row).tool === "bash_exec"
  );
}

// The held call's own tool, which a capability row names only in its output.
export function heldToolName(
  output: Record<string, unknown>,
  fallback: string,
) {
  return str(output, "tool_name")?.trim() ?? fallback;
}

// The server's words for the call, quoted as every other chain row quotes.
export function heldAskText(output: Record<string, unknown>, toolName: string) {
  const ask = str(output, "ask") ?? fallbackAsk(toolName);
  const object = str(output, "object");
  return object ? `${ask} "${object}"` : ask;
}

function settle(
  row: ChainRow,
  text: string,
  state: HeldState,
  reviewId: string | null,
  read = false,
  card?: HeldCard,
): ChainRow {
  return {
    ...withoutFullText(row),
    text,
    requiresAction: false,
    held: { state, reviewId, read, card: read ? undefined : card },
  };
}

// No card was opened, so the server has no redacted copy of the call. A command can be
// shown without one, as a card shows it as written.
function stoppedCommand(row: ChainRow): HeldCard | undefined {
  const { tool, input } = capabilityTargetRow(row);
  const command = str(asObject(input) ?? {}, "command");
  if (tool !== "bash_exec" || !command) return undefined;
  const fields = [{ key: "command", label: "Command", format: null }];
  return { args: { command }, fields, clipped: [] };
}

// The row's own line says the call ran and shows its raw input, so the hover
// must not keep it once the row says something else.
function withoutFullText(row: ChainRow): ChainRow {
  const { fullText: _dropped, ...rest } = row;
  return rest;
}

export function isHeldReadId(reviewId: string | null) {
  return !!reviewId?.startsWith(`${COPILOT_GATE_NODE_PREFIX}read-`);
}

function lowerFirst(text: string) {
  return text.charAt(0).toLowerCase() + text.slice(1);
}
