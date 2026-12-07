import { listNames } from "../../helpers";
import type {
  HomeTaskAction,
  HomeTaskApprovalGroup,
  HomeTaskCardView,
} from "../../types";
import {
  approveConfirmation,
  approveLabel,
  declineConfirmation,
  declineLabel,
} from "../GroupedApprovals/helpers";

export function getCardActions(card: HomeTaskCardView): HomeTaskAction[] {
  if (card.actions) return card.actions;
  if (card.approvals) return [{ kind: "approve" }, { kind: "decline" }];
  return [];
}

/** A group of more than one part always takes the label from its ticks, so
 *  the button says exactly what will happen. */
export function getActionLabel(
  card: HomeTaskCardView,
  action: HomeTaskAction,
  ticked: number,
) {
  const group = card.approvals;
  if (action.kind === "approve") {
    if (group && (group.parts.length > 1 || !action.label)) {
      return approveLabel(group, ticked);
    }
    return action.label ?? "Approve";
  }
  if (action.kind === "decline") {
    if (action.label) return action.label;
    return group ? declineLabel(group) : "Decline";
  }
  return action.label;
}

export function getActionConfirmation(
  card: HomeTaskCardView,
  action: HomeTaskAction,
  ticked: number,
) {
  const group = card.approvals;
  if (action.kind === "approve") {
    if (action.confirmation) return action.confirmation;
    return group
      ? approveConfirmation(group, ticked, card.expert.name)
      : "Approved.";
  }
  if (action.kind === "decline") {
    if (action.confirmation) return action.confirmation;
    return group ? declineConfirmation(group) : "Declined.";
  }
  if (action.kind === "custom") return action.confirmation ?? "";
  return "";
}

export function hasWorkPane(card: HomeTaskCardView) {
  return Boolean(
    (card.approvals && card.approvals.parts.length > 1) || card.work,
  );
}

/** A card whose one button opens the chat needs no quiet "Open in chat". */
export function opensChat(card: HomeTaskCardView) {
  const actions = getCardActions(card);
  return actions.length === 1 && actions[0].kind === "open_chat";
}

/** The ticked parts of a group by name, for where the list is not shown:
 *  "Client 1, Client 2, Client 3 and 7 more". An unticked part is left out,
 *  since approving will not act on it. */
export function partsLine(group: HomeTaskApprovalGroup, tickedIds: string[]) {
  const titles = group.parts
    .filter((part) => tickedIds.includes(part.id))
    .map((part) => part.title);
  if (titles.length <= 4) return listNames(titles);
  return `${titles.slice(0, 3).join(", ")} and ${titles.length - 3} more`;
}
