import { useRouter } from "next/navigation";
import {
  markTaskSeen,
  skipTask,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import { getChatHref } from "@/app/(platform)/copilot/components/SuggestedTasks/helpers";
import type { useSuggestedTasks } from "@/app/(platform)/copilot/components/SuggestedTasks/useSuggestedTasks";
import type { HomeTasksCallbacks } from "../HomeTasks/types";
import { RETRY_ACTION } from "./cardHelpers";
import { feedIdeas, ideaAsTask } from "./helpers";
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
}: Args): HomeTasksCallbacks {
  const router = useRouter();
  const answers = useFeedAnswers({
    answeredHere: (card) => sticky.markAnsweredHere(card.id),
    reread,
    refreshSoon,
  });

  function openChat(sessionId: string) {
    router.push(getChatHref(sessionId));
  }

  // Starts a suggested task the way the suggestions list does: to its
  // owner, marked sent with the chat it started.
  function startIdea(id: string) {
    const idea = feed
      ? feedIdeas(feed).find((i) => i.suggested_task_id === id)
      : null;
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
    onCardAction(id, actionId) {
      const card = cards.get(id);
      if (card && actionId === RETRY_ACTION) return answers.retry(card);
    },
    onNextStep(id, accept) {
      const card = cards.get(id);
      if (card) return answers.answerStep(card, accept);
    },
    onCardShown(view) {
      const card = cards.get(view.id);
      if (card?.kind !== "result" || sticky.wasSeenHere(card.id)) return;
      sticky.markSeenHere(card.id);
      void markTaskSeen(card.task.id).catch(() => undefined);
    },
    onSkip(id) {
      const card = cards.get(id);
      // The card is at the back here at once; a skip the server missed only
      // means it is back in its place on the next visit.
      if (card) void skipTask(card.task.id).catch(() => undefined);
    },
    onOpenInChat(view) {
      const card = cards.get(view.id);
      if (card) openChat(card.task.session_id);
    },
    onOpenFile(_, fileId) {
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
      const done = feed?.finished?.find((item) => item.id === task.id);
      if (done) openChat(done.session_id);
    },
    onOpenScheduledTask(task) {
      const repeat = feed?.scheduled?.find((item) => item.id === task.id);
      if (repeat) openChat(repeat.session_id);
    },
  };
}
