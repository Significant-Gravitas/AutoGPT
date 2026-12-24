import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import type { ToastState } from "@/components/useToast";
import { homeKeys } from "@/lib/api/home";
import {
  answerReviews,
  continueWithAnswers,
  listAnsweredChatReviews,
  listChatReviews,
  reviewKeys,
  type ChatRule,
  type PendingReview,
  type ReviewResult,
  type RuleScope,
} from "@/lib/api/reviews";
import { tapSend } from "@/lib/haptics";

import {
  answeredReceipt,
  elsewhereReceipt,
  goneElsewhere,
  isAccepted,
  queueItems,
  reviewAnswer,
  seededReceipts,
  turnStarts,
  unconfirmedReceipt,
  type ApprovalItem,
  type CardStatus,
  type Receipt,
} from "./helpers";

// Fast while a turn runs or a card waits, so a card answered on the web goes
// here too; slow otherwise, for a card raised by a turn this phone isn't following.
const POLL_MS = 2_000;
const IDLE_POLL_MS = 15_000;

interface Args {
  sessionID: string;
  isBusy: boolean;
  /** An answer started the chat's next turn on the server. */
  onTurnFollows: () => void;
  onToast: (toast: ToastState) => void;
}

export function useApprovalQueue({ sessionID, isBusy, onTurnFollows, onToast }: Args) {
  const queryClient = useQueryClient();
  const waiting = useQuery({
    queryKey: reviewKeys.session(sessionID),
    queryFn: () => listChatReviews(sessionID),
    refetchInterval: (query) =>
      isBusy || queueItems(query.state.data).length > 0 ? POLL_MS : IDLE_POLL_MS,
  });
  // Read once per visit: answers given before it keep their receipts, and Continue.
  const answered = useQuery({
    queryKey: reviewKeys.answered(sessionID),
    queryFn: () => listAnsweredChatReviews(sessionID),
    staleTime: Infinity,
    gcTime: 0,
  });
  const continueMutation = useMutation({ mutationFn: () => continueWithAnswers(sessionID) });
  const [receipts, setReceipts] = useState<Receipt[]>([]);
  const [statuses, setStatuses] = useState<Record<string, CardStatus>>({});
  const [failed, setFailed] = useState<string[]>([]);
  const [continued, setContinued] = useState<string[]>([]);
  const [openID, setOpenID] = useState<string | null>(null);
  const [seen, setSeen] = useState<{ key: string; items: ApprovalItem[] } | null>(null);

  const items = queueItems(waiting.data);
  const itemsKey = items.map((item) => item.key).join(",");
  // A card that leaves the server's list without an answer from here was
  // answered on the web or on Home.
  if (waiting.data && seen?.key !== itemsKey) {
    const answeredHere = new Set([
      ...receipts.map((receipt) => receipt.item.key),
      ...Object.keys(statuses),
    ]);
    const gone = goneElsewhere(seen?.items ?? [], items, answeredHere);
    if (gone.length > 0) setReceipts((prev) => [...prev, ...gone.map(elsewhereReceipt)]);
    setSeen({ key: itemsKey, items });
  }

  // Keyed by request, not review id: the server reuses an id to ask again.
  const localKeys = new Set(receipts.map((receipt) => receipt.item.key));
  const currentKeys = new Set(items.map((item) => item.key));
  const pending = items.filter((item) => !localKeys.has(item.key));
  const seeded =
    pending.length > 0
      ? seededReceipts(answered.data).filter((receipt) => !localKeys.has(receipt.item.key))
      : [];
  const shown = [...seeded, ...receipts];
  // Every card answered and off the server's list: the receipts linger, then go.
  const isSettled =
    pending.length === 0 &&
    receipts.length > 0 &&
    receipts.every((receipt) => !currentKeys.has(receipt.item.key));
  // The last card answered on the web or Home starts the next turn there too.
  const lastReceipt = receipts.at(-1);
  const elsewhereFollowKey =
    pending.length === 0 && lastReceipt?.outcome === "elsewhere" ? lastReceipt.item.key : null;

  async function refresh() {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: reviewKeys.session(sessionID) }),
      queryClient.invalidateQueries({ queryKey: homeKeys.dashboard }),
    ]).catch(() => undefined);
  }

  async function answer(item: ApprovalItem, approved: boolean, rule?: ChatRule, scope?: RuleScope) {
    const id = item.key;
    if ((statuses[id] ?? "idle") !== "idle") return;
    setFailed((prev) => prev.filter((other) => other !== id));
    setStatuses((prev) => ({ ...prev, [id]: approved ? "approving" : "rejecting" }));
    let result: ReviewResult | null = null;
    try {
      // This queue can continue, so an answer here waits for the chat's other cards.
      result = await answerReviews([reviewAnswer(item, approved, rule, scope)], {
        waitForOtherCards: true,
      });
    } catch {
      result = null;
    }
    if (result && isAccepted(result)) {
      tapSend();
      settle(answeredReceipt(item, approved), turnStarts(result));
      await refresh();
    } else {
      await refresh();
      settleUnconfirmed(item, result);
    }
    setStatuses((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
  }

  function settle(receipt: Receipt, isTurnStarting: boolean) {
    setReceipts((prev) => [...prev, receipt]);
    setOpenID((current) => (current === receipt.item.key ? null : current));
    if (isTurnStarting) onTurnFollows();
  }

  // An answer without a confirmation may still have landed, its reply lost on
  // the way back; or another device answered first, and the server refused
  // this one. Either way a card gone from the fresh list is answered, though
  // which way only a confirmation says, and the server starts the next turn
  // once none wait.
  function settleUnconfirmed(item: ApprovalItem, result: ReviewResult | null) {
    const left = queueItems(queryClient.getQueryData<PendingReview[]>(reviewKeys.session(sessionID)));
    if (left.some((other) => other.key === item.key)) {
      setFailed((prev) => [...prev, item.key]);
      return;
    }
    settle(result ? elsewhereReceipt(item) : unconfirmedReceipt(item), left.length === 0);
  }

  // Starts the turn with what is answered; the rest stay here, still answerable.
  async function continueNow() {
    try {
      await continueMutation.mutateAsync();
    } catch {
      onToast({ message: "Couldn't continue. Try again, or send a message.", tone: "error" });
      return;
    }
    setContinued(shown.map((receipt) => receipt.item.key));
    onTurnFollows();
  }

  function clearReceipts() {
    setReceipts([]);
    setContinued([]);
  }

  return {
    pending,
    receipts: shown,
    isSettled,
    elsewhereFollowKey,
    canContinue:
      pending.length > 0 && shown.some((receipt) => !continued.includes(receipt.item.key)),
    isContinuing: continueMutation.isPending,
    statusOf: (key: string) => statuses[key] ?? "idle",
    hasFailed: (key: string) => failed.includes(key),
    openItem: pending.find((item) => item.key === openID) ?? null,
    open: setOpenID,
    close: () => setOpenID(null),
    answer,
    continueNow,
    clearReceipts,
  };
}
