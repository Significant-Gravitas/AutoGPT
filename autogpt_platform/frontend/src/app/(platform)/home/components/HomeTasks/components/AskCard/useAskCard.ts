import { useId } from "react";
import type {
  HomeTaskAction,
  HomeTaskCardHandlers,
  HomeTaskCardView,
} from "../../types";
import { noneTickedReason } from "../GroupedApprovals/helpers";
import { useApprovalTicks } from "../GroupedApprovals/useApprovalTicks";
import {
  getActionConfirmation,
  getActionLabel,
  getCardActions,
} from "./helpers";

export function useAskCard(
  card: HomeTaskCardView,
  handlers: HomeTaskCardHandlers,
) {
  const headingId = useId();
  const reasonId = useId();
  const ticks = useApprovalTicks(card.approvals ?? null);
  const ticked = ticks.tickedIds.length;
  const noneTicked = Boolean(card.approvals) && ticked === 0;

  function run(action: HomeTaskAction) {
    const confirmation = getActionConfirmation(card, action, ticked);
    if (action.kind === "approve") {
      handlers.answerApprovals(
        card,
        ticks.tickedIds,
        ticks.declinedIds,
        confirmation,
      );
    } else if (action.kind === "decline") {
      const all = card.approvals?.parts.map((part) => part.id) ?? [];
      handlers.answerApprovals(card, [], all, confirmation);
    } else if (action.kind === "open_chat") {
      handlers.openInChat(card);
    } else {
      handlers.runAction(card, action.id);
    }
  }

  const buttons = getCardActions(card).map((action, index) => ({
    key: `${action.kind}-${index}`,
    label: getActionLabel(card, action, ticked),
    isPrimary: index === 0,
    disabled: action.kind === "approve" && noneTicked,
    onClick: () => run(action),
  }));

  return {
    headingId,
    reasonId,
    ticks,
    buttons,
    reason:
      noneTicked && card.approvals ? noneTickedReason(card.approvals) : null,
  };
}
