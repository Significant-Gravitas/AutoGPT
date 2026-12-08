import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";

// A chat's review of a computer-use call on the person's own computer
// (backend COMPUTER_USE_NODE_PREFIX). It is read by someone who has never
// seen a workflow, so its card shows no node, no id and no JSON.
export const COMPUTER_USE_NODE_PREFIX = "copilot-computer-";

export const REMEMBER_FOR_THIS_CHAT = "Allow for the rest of this chat";

export interface ComputerUseCall {
  reason: string;
  cannotBeUndone: boolean;
  tool: string;
  arguments: Record<string, unknown>;
  // Whether "Allow for the rest of this chat" is on when the card opens.
  remember: boolean;
}

export function isComputerUseReview(nodeId: string | null | undefined) {
  return !!nodeId?.startsWith(COMPUTER_USE_NODE_PREFIX);
}

/** What a computer-use review's card shows, from the payload the server
 *  built; null for any other review. */
export function computerUseCall(
  review: PendingHumanReviewModel,
): ComputerUseCall | null {
  if (!review.node_exec_id.startsWith(COMPUTER_USE_NODE_PREFIX)) return null;
  const payload = review.payload;
  if (!isPlainObject(payload)) return null;
  return {
    reason: typeof payload.reason === "string" ? payload.reason : "",
    cannotBeUndone: payload.cannot_be_undone === true,
    tool: typeof payload.tool === "string" ? payload.tool : "",
    arguments: isPlainObject(payload.arguments) ? payload.arguments : {},
    remember: payload.remember === true,
  };
}

/** The call as fields a person can read: the tool, then its arguments, with
 *  a list shown as numbered entries or as its values on one line. */
export function callFields(call: ComputerUseCall): Record<string, unknown> {
  const shown: Record<string, unknown> = { tool: call.tool };
  if (Object.keys(call.arguments).length > 0)
    shown.arguments = withoutLists(call.arguments);
  return shown;
}

function withoutLists(value: unknown): unknown {
  if (Array.isArray(value)) {
    if (value.every((item) => typeof item !== "object" || item === null))
      return value.map(String).join(", ");
    return Object.fromEntries(
      value.map((item, index) => [String(index + 1), withoutLists(item)]),
    );
  }
  if (isPlainObject(value))
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [key, withoutLists(item)]),
    );
  return value;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
