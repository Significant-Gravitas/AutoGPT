import { useId } from "react";
import type {
  HomeTaskAction,
  HomeTaskCardHandlers,
  HomeTaskCardView,
} from "../../types";
import { useCardAnswer } from "../../useCardAnswer";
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
  const answer = useCardAnswer();
  const ticked = ticks.tickedIds.length;
  const noneTicked = Boolean(card.approvals) && ticked === 0;

  function send(action: HomeTaskAction) {
    const confirmation = getActionConfirmation(card, action, ticked);
    if (action.kind === "approve") {
      return handlers.answerApprovals(
        card,
        ticks.tickedIds,
        ticks.declinedIds,
        confirmation,
      );
    }
    if (action.kind === "decline") {
      const all = card.approvals?.parts.map((part) => part.id) ?? [];
      return handlers.answerApprovals(card, [], all, confirmation);
    }
    if (action.kind === "open_chat") return handlers.openInChat(card);
    return handlers.runAction(card, action.id, confirmation);
  }

  const buttons = getCardActions(card).map((action, index) => {
    const key = `${action.kind}-${index}`;
    return {
      key,
      label: getActionLabel(card, action, ticked),
      isPrimary: index === 0,
      isBusy: answer.busyKey === key,
      disabled:
        (action.kind === "approve" && noneTicked) ||
        (answer.isBusy && answer.busyKey !== key),
      onClick: () => void answer.run(key, () => send(action)),
    };
  });

  return {
    headingId,
    reasonId,
    ticks,
    buttons,
    isBusy: answer.isBusy,
    error: answer.error,
    reason:
      noneTicked && card.approvals ? noneTickedReason(card.approvals) : null,
  };
}
