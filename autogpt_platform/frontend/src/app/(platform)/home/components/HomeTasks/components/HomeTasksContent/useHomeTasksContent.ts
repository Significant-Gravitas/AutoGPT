import { useId } from "react";
import { getHeading } from "../../heading";
import { isNewResult, placeOf } from "../../helpers";
import type { HomeTasksCallbacks } from "../../handlerTypes";
import { liveTeam, waitingNames, workingNames } from "../../teamHelpers";
import type { HomeTaskCardView, HomeTasksView } from "../../types";
import { useCardQueue } from "../../useCardQueue";
import { useCardShown } from "../../useCardShown";
import { useFocusOnMount } from "../../useFocusOnMount";
import { FOCUS_HEADING } from "../../useFrontCard";
import { useHomeSheets } from "../../useHomeSheets";
import { useTrialReceipt } from "../../useTrialReceipt";
import { motionCount, motionRows } from "../InMotionList/helpers";
import { getWorkLists } from "../TaskListSheet/helpers";
import { getReceiptHeading } from "../TrialReceipt/helpers";

/** Everything Home's sections are drawn from: the cards' queue, the team as
 *  the cards still open say, what is in motion, the heading, the sheets. */
export function useHomeTasksContent(
  view: HomeTasksView,
  callbacks: HomeTasksCallbacks,
) {
  const headingId = useId();
  const trial = useTrialReceipt(view.receipt);
  const queue = useCardQueue(view.cards, callbacks);
  const answered = queue.answeredSince(view.readAt);
  const team = liveTeam(view.team, queue.open, answered);
  const sheets = useHomeSheets({ ...view, team }, queue.open, callbacks);
  const receipt = trial.receipt;
  // While the receipt leads, no card is on screen, so none is reported
  // shown (a result's is what marks it seen).
  const current = receipt ? null : queue.current;
  function reportShown(card: HomeTaskCardView) {
    callbacks.onCardShown?.(card, placeOf(card, queue.open));
  }
  useCardShown(current, reportShown);
  const inMotion = motionRows(view.inMotion, queue.decisions, answered);
  const moving = motionCount(inMotion, team);
  const working = workingNames(team);
  const newResults = queue.results.filter(isNewResult).length;
  const heading = receipt
    ? getReceiptHeading(receipt, {
        waiting: queue.decisions.length,
        waitingOn: waitingNames(queue.decisions),
        working,
      })
    : getHeading(view, {
        decisions: queue.decisions,
        results: newResults,
        inMotion: moving,
        isSkipped: queue.isSkipped,
      });
  useFocusOnMount(headingId, queue.focusFor(FOCUS_HEADING));
  useFocusOnMount(headingId, trial.focus);
  const isQuiet =
    !queue.decisions.length &&
    !newResults &&
    !(view.attentionCount ?? 0) &&
    !moving &&
    !view.scheduled.length;
  const showStarter =
    !receipt && isQuiet && Boolean(view.starter?.starters.length);

  return {
    headingId,
    heading,
    trial,
    queue,
    team,
    sheets,
    receipt,
    current,
    reportShown,
    inMotion,
    working,
    lists: getWorkLists(view, receipt),
    showStarter,
    showIdea: !receipt && isQuiet && !showStarter,
    stepProps: {
      open: queue.decisions,
      currentId: current?.id ?? "",
      doneCount: queue.doneCount,
      isSkipped: queue.isSkipped,
      onSelect: (id: string) => queue.select(id),
      onPick: (id: string) => queue.select(id, { focusCard: true }),
    },
  };
}
