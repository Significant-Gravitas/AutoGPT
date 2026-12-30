import { useRouter } from "next/navigation";
import {
  skipTask,
  useMarkTaskSeen,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { useSuggestedTasks } from "@/app/(platform)/copilot/components/SuggestedTasks/useSuggestedTasks";
import { taskChatHref } from "@/app/(platform)/copilot/components/ChatTasks/helpers";
import type { HomeTasksCallbacks } from "../HomeTasks/handlerTypes";
import { RETRY_ACTION } from "./cardHelpers";
import { feedIdeas, ideaAsTask } from "./helpers";
import { useCardEvents } from "./useCardEvents";
import { useFeedAnswers } from "./useFeedAnswers";
import type { useStickyCards } from "./useStickyCards";

interface Args {
  feed: HomeFeed | null;
  /** Every card on the page by its id there. */
  cards: Map<string, HomeTaskCard>;
  sticky: ReturnType<typeof useStickyCards>;
  suggestions: ReturnType<typeof useSuggestedTasks>;
  refreshSoon: () => void;
  reread: () => Promise<HomeFeed | null>;
  onAnotherIdea: () => void;
  onMessageExpert: (expertId: string | null) => void;
}

/** What every button on Home's cards does. */
export function useFeedCallbacks({
  feed,
  cards,
  sticky,
  suggestions,
  refreshSoon,
  reread,
  onAnotherIdea,
  onMessageExpert,
}: Args) {
  const router = useRouter();
  const answers = useFeedAnswers({ sticky, reread, refreshSoon });
  const events = useCardEvents(feed?.tasks_group);
  // The card counts as seen here at once; a failed report to the server is
  // sent again, twice at most, so one blip does not bring it back as New.
  const seen = useMarkTaskSeen({ mutation: { retry: 2 } });

  // The task's chat, opened at the task's card. The chat lands on the card
  // itself; Next's own scroll to the link's `#task-` would scroll the card
  // into view first, and every box around it with it.
  function openChat(
    task: Pick<TaskView, "id" | "session_id" | "organization_id" | "team_id">,
  ) {
    router.push(taskChatHref(task), { scroll: false });
  }

  // A result opened from Home has been seen, wherever on Home it was:
  // the card, a teammate's sheet, its file. One seen before is not sent
  // again.
  function markSeen(id: string) {
    const card = cards.get(id);
    if (card?.kind !== "result" || card.task.seen || sticky.wasSeenHere(id))
      return;
    sticky.markSeenHere(id);
    seen.mutate({ taskId: card.task.id });
  }

  // Starts a suggested task the way the suggestions list does: to its
  // owner, marked sent with the chat it started.
  function startIdea(id: string) {
    const offered = feed
      ? [
          ...feedIdeas(feed),
          ...(feed.receipt?.starter ? [feed.receipt.starter] : []),
        ]
      : [];
    const idea = offered.find((i) => i.suggested_task_id === id);
    const task =
      suggestions.allTasks.find((item) => item.id === id) ??
      (idea ? ideaAsTask(idea) : null);
    if (task) suggestions.sendTask(task);
  }

  return {
    onAnswerApprovals(id, approvedIds, declinedIds) {
      const card = cards.get(id);
      if (card) return answers.answerApprovals(card, approvedIds, declinedIds);
    },
    onAnswerQuestion(id, choiceId) {
      const card = cards.get(id);
      const option = card?.options?.[Number(choiceId)];
      if (card && option !== undefined)
        return answers.answerQuestion(card, option);
    },
    onCardAction(id, actionId) {
      const card = cards.get(id);
      if (card && actionId === RETRY_ACTION) return answers.retry(card);
    },
    onNextStep(id, accept) {
      const card = cards.get(id);
      if (card) return answers.answerStep(card, accept);
    },
    onCardShown(view, place) {
      const card = cards.get(view.id);
      if (!card) return;
      events.cardShown(card, place);
      markSeen(view.id);
    },
    onSkip(id, place) {
      const card = cards.get(id);
      if (!card) return;
      events.cardSkipped(card, place);
      // The card is at the back here at once; a skip the server missed only
      // means it is back in its place on the next visit.
      sticky.markSkippedHere(id);
      void skipTask(card.task.id).catch(() => undefined);
    },
    onOpenInChat(view) {
      const card = cards.get(view.id);
      if (!card) return;
      markSeen(view.id);
      openChat(card.task);
    },
    onOpenFile(id, fileId) {
      markSeen(id);
      window.open(
        `/api/proxy/api/workspace/files/${encodeURIComponent(fileId)}/download`,
        "_blank",
        "noopener,noreferrer",
      );
    },
    onStartIdea: (idea) => startIdea(idea.id),
    onAcceptStarter: (starter) => startIdea(starter.id),
    onAnotherIdea,
    onMessageExpert,
    onOpenFinishedTask(task) {
      const done = [
        ...(feed?.finished ?? []),
        ...(feed?.receipt?.finished_tasks ?? []),
      ].find((item) => item.id === task.id);
      if (done) openChat(done);
    },
    onOpenScheduledTask(task) {
      const repeat = [
        ...(feed?.scheduled ?? []),
        ...(feed?.receipt?.scheduled_tasks ?? []),
      ].find((item) => item.id === task.id);
      if (repeat) openChat(repeat);
    },
    onOpenWorkingTask(task) {
      if (task.sessionId)
        openChat({
          id: task.id,
          session_id: task.sessionId,
          organization_id: task.organizationId,
          team_id: task.teamId,
        });
    },
  } satisfies HomeTasksCallbacks;
}
