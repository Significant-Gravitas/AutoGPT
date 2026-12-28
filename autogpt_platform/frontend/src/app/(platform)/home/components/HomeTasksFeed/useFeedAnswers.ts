import {
  continueTask,
  continueText,
} from "@/app/(platform)/copilot/components/ChatTasks/continueTask";
import {
  answerNextStep,
  answerTaskQuestion,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import { okData } from "@/app/api/helpers";
import { useProcessReviews } from "@/hooks/useProcessReviews";
import { useOrgTeamStore } from "@/services/org-team/store";
import type { HomeTaskAnswerOutcome } from "../HomeTasks/handlerTypes";
import { reviewIdOf, reviewScopeOf } from "./approvalCard";
import { toExpertView } from "./expertHelpers";
import {
  ANSWER_FAILED,
  isReviewConflict,
  nextStepFailure,
  partsAnsweredElsewhere,
  questionFailure,
} from "./answerHelpers";
import { viewIdOf } from "./helpers";

interface Args {
  /** The page's record of answers sent from here (see useStickyCards). */
  sticky: {
    markSending: (id: string, isSending: boolean) => void;
    markAnsweredHere: (id: string) => void;
    markTaskAnswered: (taskId: string) => void;
  };
  /** Reads the feed again now and resolves to it. */
  reread: () => Promise<HomeFeed | null>;
  /** Reads the feed again shortly, once a burst of answers settles. */
  refreshSoon: () => void;
}

/** What the answers on Home send, and what each outcome says. A conflict
 *  reads the feed again before deciding: the card gone means it was
 *  answered elsewhere; still there, what is left of it stays to answer. */
export function useFeedAnswers({ sticky, reread, refreshSoon }: Args) {
  const { processReviews } = useProcessReviews();
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  const teamID = useOrgTeamStore((state) => state.activeTeamID);

  // While an answer is on its way its card stays put, whatever a feed read
  // says meanwhile; once it settles, the card goes only if it was answered.
  async function sending(
    card: HomeTaskCard,
    send: () => Promise<HomeTaskAnswerOutcome>,
  ) {
    const id = viewIdOf(card);
    sticky.markSending(id, true);
    const outcome = await send();
    if (outcome.kind === "failed") sticky.markSending(id, false);
    else sticky.markAnsweredHere(id);
    if (outcome.kind === "done") sticky.markTaskAnswered(card.task.id);
    return outcome;
  }

  function landed(text?: string): HomeTaskAnswerOutcome {
    refreshSoon();
    return { kind: "done", text };
  }

  async function afterConflict(
    card: HomeTaskCard,
  ): Promise<HomeTaskAnswerOutcome> {
    const feed = await reread();
    const id = viewIdOf(card);
    const still = feed?.cards?.find((item) => viewIdOf(item) === id);
    if (!still) return { kind: "elsewhere" };
    return { kind: "failed", message: partsAnsweredElsewhere(card, still) };
  }

  function answerApprovals(
    card: HomeTaskCard,
    approvedIds: string[],
    declinedIds: string[],
  ) {
    const parts = new Map(
      (card.approvals ?? []).map((part) => [part.review_id, part]),
    );
    const answer = (ids: string[], approved: boolean) =>
      ids.flatMap((id) => {
        const part = parts.get(id);
        return part ? [{ node_exec_id: reviewIdOf(part), approved }] : [];
      });
    const reviews = [...parts.values()].map((part) =>
      reviewScopeOf(part, card.task.session_id, {
        organization_id: orgID,
        team_id: teamID,
      }),
    );
    return sending(card, async () => {
      try {
        await processReviews(
          [...answer(approvedIds, true), ...answer(declinedIds, false)],
          reviews,
          { surface: "home" },
        );
        return landed();
      } catch (error) {
        if (isReviewConflict(error)) return afterConflict(card);
        return { kind: "failed", message: ANSWER_FAILED };
      }
    });
  }

  // The question's time goes back with the pick, so a question asked again
  // since the card was read takes no answer meant for the one before.
  function answerQuestion(card: HomeTaskCard, option: string) {
    return sending(card, async () => {
      try {
        await answerTaskQuestion(card.task.id, {
          option,
          asked_at: card.created_at,
        });
        return landed();
      } catch (error) {
        const failure = questionFailure(error, toExpertView(card.expert).name);
        if (failure.answered) return afterConflict(card);
        return { kind: "failed", message: failure.message };
      }
    });
  }

  function answerStep(card: HomeTaskCard, accept: boolean) {
    const name = toExpertView(card.expert).name;
    return sending(card, async () => {
      try {
        const response = await answerNextStep(card.task.id, {
          accept,
          surface: "home",
        });
        if (!accept) return landed();
        const repeats = Boolean(okData(response)?.routine_id);
        return landed(
          repeats ? `${name} will do this on a schedule now.` : undefined,
        );
      } catch (error) {
        const failure = nextStepFailure(error, name);
        if (failure.answered) return afterConflict(card);
        return { kind: "failed", message: failure.message };
      }
    });
  }

  function retry(card: HomeTaskCard) {
    const name = toExpertView(card.expert).name;
    return sending(card, async () => {
      const outcome = await continueTask(card.task.session_id);
      if (outcome.kind === "started") return landed();
      const message = continueText(outcome, name, "home");
      if (outcome.kind === "running") return landed(message);
      return { kind: "failed", message };
    });
  }

  return { answerApprovals, answerQuestion, answerStep, retry };
}
