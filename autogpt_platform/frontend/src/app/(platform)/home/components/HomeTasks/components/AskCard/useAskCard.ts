import { useEffect, useId, useRef } from "react";
import type {
  HomeTaskAction,
  HomeTaskCardView,
  HomeTaskChoice,
} from "../../types";
import type { HomeTaskCardHandlers } from "../../handlerTypes";
import { noneTickedReason } from "../GroupedApprovals/helpers";
import { useApprovalTicks } from "../GroupedApprovals/useApprovalTicks";
import { useIsOffline } from "../../useIsOffline";
import {
  getActionConfirmation,
  getActionLabel,
  getCardActions,
} from "./helpers";

// A pick's busy key, as the card queue sets it.
const CHOICE = "choice-";

function choiceKey(choice: HomeTaskChoice) {
  return `${CHOICE}${choice.id}`;
}

/** An answer given offline waits: the buttons stay busy until it goes. */
export const OFFLINE_REASON =
  "You're offline. Your answer goes when you're back online.";

export function useAskCard(
  card: HomeTaskCardView,
  handlers: HomeTaskCardHandlers,
) {
  const headingId = useId();
  const reasonId = useId();
  const { busyKey, error, unticked } = handlers.stateOf(card);
  const isBusy = busyKey !== null;
  const isOffline = useIsOffline();
  const ticks = useApprovalTicks(card.approvals ?? null, {
    unticked,
    onChange: (ids) => handlers.setUnticked(card, ids),
    disabled: isBusy,
  });
  const ticked = ticks.tickedIds.length;
  const noneTicked = Boolean(card.approvals) && ticked === 0;
  const pressed = useRef<string | null>(null);
  const buttonId = (key: string) => `${headingId}-${key}`;

  // A busy button can't hold focus, so a browser drops it to the page.
  // When the answer did not land, the button or choice pressed takes it
  // back.
  useEffect(() => {
    const key = pressed.current;
    if (!error || busyKey || !key) return;
    const held = document.activeElement;
    if (held && held !== document.body) return;
    document.getElementById(`${headingId}-${key}`)?.focus();
  }, [error, busyKey, headingId]);

  function send(key: string, action: HomeTaskAction) {
    const confirmation = getActionConfirmation(card, action, ticked);
    if (action.kind === "approve") {
      return handlers.answerApprovals(
        card,
        key,
        ticks.tickedIds,
        ticks.declinedIds,
        confirmation,
      );
    }
    if (action.kind === "decline") {
      const all = card.approvals?.parts.map((part) => part.id) ?? [];
      return handlers.answerApprovals(card, key, [], all, confirmation);
    }
    if (action.kind === "open_chat") return handlers.openInChat(card);
    return handlers.runAction(card, key, action.id, confirmation);
  }

  function choose(choice: HomeTaskChoice) {
    pressed.current = choiceKey(choice);
    handlers.answerQuestion(card, choice);
  }

  const buttons = getCardActions(card).map((action, index) => {
    const key = `${action.kind}-${index}`;
    return {
      key,
      id: buttonId(key),
      label: getActionLabel(card, action, ticked),
      isPrimary: index === 0,
      isApprove: action.kind === "approve",
      isBusy: busyKey === key,
      disabled: (action.kind === "approve" && noneTicked) || isBusy,
      onClick: () => {
        pressed.current = key;
        send(key, action);
      },
    };
  });

  return {
    headingId,
    reasonId,
    ticks,
    buttons,
    choose,
    choiceIdOf: (choice: HomeTaskChoice) => buttonId(choiceKey(choice)),
    busyChoiceId: busyKey?.startsWith(CHOICE)
      ? busyKey.slice(CHOICE.length)
      : null,
    isBusy,
    error,
    reason:
      isBusy && isOffline
        ? OFFLINE_REASON
        : noneTicked && card.approvals
          ? noneTickedReason(card.approvals)
          : null,
  };
}
