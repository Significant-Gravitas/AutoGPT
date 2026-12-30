import { useContext, useEffect, useRef, useState } from "react";
import {
  type postV2ContinueChatWithAnsweredReviewsResponse,
  usePostV2ContinueChatWithAnsweredReviews,
} from "@/app/api/__generated__/endpoints/executions/executions";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { ReviewStatus } from "@/app/api/__generated__/models/reviewStatus";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useProcessReviews } from "@/hooks/useProcessReviews";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { chatAnswerSurface } from "../../taskEmailLanding";
import type { HeldReceipt } from "@/app/(platform)/home/components/NeedsYou/useHeldReview";
import { HeldOutcomesContext } from "../ChatMessagesContainer/HeldOutcomesContext";
import { useHeldAnswersStore } from "./heldAnswersStore";
import type { CardStatus } from "./components/ApprovalCard/ApprovalCard";
import {
  type ApprovalItem,
  type ChatRule,
  type RuleScope,
  isHeldRead,
  reviewAnswer,
  toApprovalItem,
} from "./helpers";
import { duration } from "@/components/styles/motion";

export interface Receipt extends HeldReceipt {
  item: ApprovalItem;
}

interface Args {
  items: ApprovalItem[];
  answered?: PendingHumanReviewModel[];
  // Cards that moved into a task card: gone from here, not answered.
  movedAway?: ReadonlySet<string>;
  // Until the chat's task list answers, nothing shows and nothing counts as
  // gone: a card may be on its way into a task card, or still be the chat's.
  waiting?: boolean;
  // Whether the chat's turn starts now; false while other cards still wait.
  onAnswered: (turnFollows: boolean) => void;
  onContinued?: () => void;
}

// How long the box lingers once nothing waits, then how long it fades.
const LINGER_MS = 1000;
const FADE_MS = duration.base * 1000;

export function useApprovalQueue({
  items,
  answered,
  movedAway,
  waiting = false,
  onAnswered,
  onContinued,
}: Args) {
  const outcomes = useContext(HeldOutcomesContext);
  const { processReviews } = useProcessReviews();
  const tasksOn = useGetFlag(Flag.EXPERT_TASKS) === true;
  // Every card in the box is the same chat's, so its scope is the chat's.
  const chatScope = items[0]?.scope;
  const { mutateAsync: continueChat, isPending: isContinuing } =
    usePostV2ContinueChatWithAnsweredReviews({
      request: chatScope
        ? getTenantRequestInit(
            chatScope.organization_id ?? null,
            chatScope.team_id ?? null,
          )
        : undefined,
    });
  const recordAnswers = useHeldAnswersStore((state) => state.record);
  const [statuses, setStatuses] = useState<Record<string, CardStatus>>({});
  const [failed, setFailed] = useState<string[]>([]);
  const [receipts, setReceipts] = useState<Receipt[]>([]);
  const [openId, setOpenId] = useState<string | null>(null);
  const [confirmRejectAll, setConfirmRejectAll] = useState(false);
  // The receipts themselves, since an id can come back with a new answer.
  const [continued, setContinued] = useState<Set<Receipt>>(new Set());
  // The cards waiting when the box collapsed; a new one opens it again.
  const [collapsedOver, setCollapsedOver] = useState<Set<string> | null>(null);
  const [leaving, setLeaving] = useState(false);
  // The review dialog lists these receipts, so the box stays while it is open.
  const [reviewing, setReviewing] = useState(false);
  const seen = useRef(new Map<string, ApprovalItem>());
  const answeredHere = useRef(new Set<string>());
  const seeded = useRef(false);

  // Answers given before a reload keep their receipts, and with them Close and continue.
  useEffect(() => {
    if (seeded.current || answered === undefined) return;
    seeded.current = true;
    setReceipts((prev) => [
      ...answered
        .filter(
          (row) => !prev.some((r) => r.item.reviewId === row.node_exec_id),
        )
        .map((row) => {
          const item = toApprovalItem(row);
          const approved = row.status === ReviewStatus.APPROVED;
          return {
            item,
            outcome: approved ? ("approved" as const) : ("rejected" as const),
            text: receiptText(item, approved),
          };
        }),
      ...prev,
    ]);
  }, [answered]);

  // A card that leaves the poll without an answer from here was answered on
  // Home or another tab; one that moved into a task card was not answered.
  useEffect(() => {
    if (waiting) return;
    const current = new Set(items.map((item) => item.reviewId));
    const gone = [...seen.current.values()].filter(
      (item) =>
        !current.has(item.reviewId) &&
        !answeredHere.current.has(item.reviewId) &&
        !movedAway?.has(item.reviewId),
    );
    // A card new to the poll waits, whatever became of one before it: the gate
    // deletes a decided card, so the same call asked again gets its old id back.
    const asked = new Set(
      [...current].filter((reviewId) => !seen.current.has(reviewId)),
    );
    if (gone.length > 0 || asked.size > 0) {
      setReceipts((prev) => [
        ...prev.filter((r) => !asked.has(r.item.reviewId)),
        ...gone.map((item) => ({
          item,
          outcome: "elsewhere" as const,
          text: "Answered elsewhere",
        })),
      ]);
    }
    asked.forEach((reviewId) => answeredHere.current.delete(reviewId));
    seen.current = new Map(items.map((item) => [item.reviewId, item]));
  }, [items, movedAway, waiting]);

  async function answer(
    batch: ApprovalItem[],
    approved: boolean,
    rule?: ChatRule,
    scope?: RuleScope,
  ) {
    const ids = batch.map((item) => item.reviewId);
    setFailed((prev) => prev.filter((id) => !ids.includes(id)));
    setStatuses((prev) => ({
      ...prev,
      ...Object.fromEntries(
        ids.map((id) => [id, approved ? "approving" : "rejecting"]),
      ),
    }));
    ids.forEach((id) => answeredHere.current.add(id));
    let ok = false;
    let turnFollows = true;
    // Where it was given, for the task events: tasks on only.
    const surface = tasksOn
      ? chatAnswerSurface(batch[0]?.scope.session_id)
      : undefined;
    try {
      const res = await processReviews(
        batch.map((item) => reviewAnswer(item, approved, rule, scope)),
        batch.map((item) => item.scope),
        // This box can continue, so an answer here waits for the chat's others.
        { waitForOtherCards: true, surface },
      );
      ok = isAccepted(res);
      turnFollows = isTurnStarting(res);
    } catch {
      ok = false;
    }
    if (ok) {
      recordAnswers(ids, approved);
      setReceipts((prev) => [
        ...prev,
        ...batch.map((item) => ({
          item,
          outcome: approved ? ("approved" as const) : ("rejected" as const),
          text: receiptText(item, approved),
        })),
      ]);
      setConfirmRejectAll(false);
      onAnswered(turnFollows);
    } else {
      ids.forEach((id) => answeredHere.current.delete(id));
      setFailed((prev) => [...prev, ...ids]);
    }
    setStatuses((prev) => {
      const next = { ...prev };
      ids.forEach((id) => delete next[id]);
      return next;
    });
    return ok;
  }

  // Starts the turn with what is answered; the rest stay here, still answerable.
  async function continueNow() {
    const chatSessionId = pending[0]?.scope.session_id;
    if (!chatSessionId) return;
    try {
      assertContinued(await continueChat({ chatSessionId }));
    } catch {
      toast({
        title: "Could not continue",
        description: "Try again, or send a message to continue.",
        variant: "destructive",
      });
      return;
    }
    setContinued(new Set(shown));
    setCollapsedOver(new Set(pending.map((item) => item.reviewId)));
    onContinued?.();
  }

  const receiptIds = new Set(receipts.map((r) => r.item.reviewId));
  const currentIds = new Set(items.map((item) => item.reviewId));
  const pending = items.filter((item) => !receiptIds.has(item.reviewId));
  // A receipt stays until the chain row shows the answer.
  const shown = receipts.filter((r) =>
    r.item.toolCallId
      ? !outcomes.has(r.item.toolCallId)
      : currentIds.has(r.item.reviewId),
  );
  // Once every card is answered and off the server's list, the box leaves; a
  // card still listed would come back if its receipt went with it.
  const settled =
    !waiting &&
    !reviewing &&
    pending.length === 0 &&
    shown.length > 0 &&
    shown.every((r) => !currentIds.has(r.item.reviewId));

  useEffect(() => {
    if (!settled) return;
    const fade = setTimeout(() => setLeaving(true), LINGER_MS);
    const gone = setTimeout(
      () => setReceipts([]),
      LINGER_MS + (prefersReducedMotion() ? 0 : FADE_MS),
    );
    return () => {
      clearTimeout(fade);
      clearTimeout(gone);
      setLeaving(false);
    };
  }, [settled]);

  return {
    pending,
    receipts: shown,
    leaving,
    // Every answer given here, for the review dialog's sidebar.
    answered: receipts,
    setReviewing,
    canContinue: pending.length > 0 && shown.some((r) => !continued.has(r)),
    isContinuing,
    continueNow,
    collapsed:
      collapsedOver !== null &&
      pending.length > 0 &&
      pending.every((item) => collapsedOver.has(item.reviewId)),
    expand: () => setCollapsedOver(null),
    statusOf: (id: string) => statuses[id] ?? "idle",
    hasFailed: (id: string) => failed.includes(id),
    openId,
    setOpenId,
    confirmRejectAll,
    setConfirmRejectAll,
    answer,
  };
}

function isAccepted(
  res: Awaited<
    ReturnType<ReturnType<typeof useProcessReviews>["processReviews"]>
  >,
) {
  return res.status === 200 && res.data.failed_count === 0;
}

function assertContinued(res: postV2ContinueChatWithAnsweredReviewsResponse) {
  if (res.status !== 204) throw new Error(`status ${res.status}`);
}

// False while the chat's other cards still wait for an answer.
function isTurnStarting(
  res: Awaited<
    ReturnType<ReturnType<typeof useProcessReviews>["processReviews"]>
  >,
) {
  return !(res.status === 200 && res.data.awaiting_other_cards);
}

function receiptText(item: ApprovalItem, approved: boolean) {
  if (isHeldRead(item)) return approved ? "Released" : "Kept out";
  return approved ? "Approved" : "Rejected";
}

function prefersReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}
