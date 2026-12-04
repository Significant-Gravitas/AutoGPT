import { postV2ContinueSession } from "@/app/api/__generated__/endpoints/chat/chat";
import { answerNextStep } from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import type { HomeTaskCard } from "@/app/api/__generated__/models/homeTaskCard";
import { okData } from "@/app/api/helpers";
import { useProcessReviews } from "@/hooks/useProcessReviews";
import type { HomeTaskAnswerOutcome } from "../HomeTasks/types";
import { reviewIdOf } from "./approvalCard";
import { toExpertView } from "./expertHelpers";
import {
  ANSWER_FAILED,
  partsAnsweredElsewhere,
  retryFailure,
  statusOf,
} from "./answerHelpers";

interface Args {
  /** Marks a card answered from this page, so its leaving says nothing. */
  answeredHere: (card: HomeTaskCard) => void;
  /** Reads the feed again now and resolves to it. */
  reread: () => Promise<HomeFeed | null>;
  /** Reads the feed again shortly, once a burst of answers settles. */
  refreshSoon: () => void;
}

/** What the answers on Home send, and what each outcome says. A conflict
 *  reads the feed again before deciding: the card gone means it was
 *  answered elsewhere; still there, what is left of it stays to answer. */
export function useFeedAnswers({ answeredHere, reread, refreshSoon }: Args) {
  const { processReviews } = useProcessReviews();

  function landed(card: HomeTaskCard, text?: string): HomeTaskAnswerOutcome {
    answeredHere(card);
    refreshSoon();
    return { kind: "done", text };
  }

  async function afterConflict(
    card: HomeTaskCard,
  ): Promise<HomeTaskAnswerOutcome> {
    const feed = await reread();
    const still = feed?.cards?.find((item) => item.id === card.id);
    if (!still) {
      answeredHere(card);
      return { kind: "elsewhere" };
    }
    return { kind: "failed", message: partsAnsweredElsewhere(card, still) };
  }

  async function answerApprovals(
    card: HomeTaskCard,
    approvedIds: string[],
    declinedIds: string[],
  ): Promise<HomeTaskAnswerOutcome> {
    const parts = new Map(
      (card.approvals ?? []).map((part) => [part.review_id, part]),
    );
    const answer = (ids: string[], approved: boolean) =>
      ids.flatMap((id) => {
        const part = parts.get(id);
        return part ? [{ node_exec_id: reviewIdOf(part), approved }] : [];
      });
    const reviews = [...parts.values()].flatMap((part) =>
      part.review ? [part.review] : [],
    );
    try {
      await processReviews(
        [...answer(approvedIds, true), ...answer(declinedIds, false)],
        reviews,
        { surface: "home" },
      );
      return landed(card);
    } catch (error) {
      const status = statusOf(error);
      if (status === 404 || status === 409) return afterConflict(card);
      return { kind: "failed", message: ANSWER_FAILED };
    }
  }

  async function answerStep(
    card: HomeTaskCard,
    accept: boolean,
  ): Promise<HomeTaskAnswerOutcome> {
    const name = toExpertView(card.expert).name;
    try {
      const response = await answerNextStep(card.task.id, { accept });
      if (!accept) return landed(card);
      const repeats = Boolean(okData(response)?.routine_id);
      return landed(
        card,
        repeats ? `${name} will do this on a schedule now.` : undefined,
      );
    } catch (error) {
      if (statusOf(error) === 409) return afterConflict(card);
      return { kind: "failed", message: ANSWER_FAILED };
    }
  }

  async function retry(card: HomeTaskCard): Promise<HomeTaskAnswerOutcome> {
    const name = toExpertView(card.expert).name;
    try {
      await postV2ContinueSession(card.task.session_id, null);
      return landed(card);
    } catch (error) {
      const failure = retryFailure(error, name);
      if (failure.busy) return landed(card, failure.message);
      return { kind: "failed", message: failure.message };
    }
  }

  return { answerApprovals, answerStep, retry };
}
