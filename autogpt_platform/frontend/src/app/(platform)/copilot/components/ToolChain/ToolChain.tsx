"use client";

import { useStableCallback } from "@/hooks/useStableCallback";
import {
  ArrowDown01Icon,
  SentIcon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import {
  AnimatePresence,
  domAnimation,
  LazyMotion,
  m,
  useReducedMotion,
} from "framer-motion";
import {
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useChatUsageOrganization } from "../../ChatUsageOrganizationContext";
import { toastSendFailure } from "../../helpers/sendFailureToast";
import { useCopilotChatActions } from "../CopilotChatActionsProvider/useCopilotChatActions";
import { AnsweredQuestions } from "../AnsweredQuestions/AnsweredQuestions";
import { ChainActionCard } from "../ChainActionCard/ChainActionCard";
import { AnsweredQuestionsContext } from "../QuestionDock/AnsweredQuestionsContext";
import { PendingQuestionsContext } from "../QuestionDock/PendingQuestionsContext";
import type { MessagePart } from "../ChatMessagesContainer/helpers";
import { ACCORDION_PANEL, accordionState, PANEL_REVEAL } from "./accordion";
import {
  buildChainReply,
  ChainActionsContext,
  type ChainActionEntry,
  uniqueChainEntries,
} from "./chainActions";
import { useCredentialFailureCounters } from "./useCredentialFailureCounters";
import { HeldOutcomesContext } from "../ChatMessagesContainer/HeldOutcomesContext";
import { ChatCopyContext } from "../ChatMessagesContainer/ChatCopyContext";
import { ChainRowView, rowHasContent } from "./ChainRowView";
import { useNoteRunningSteps } from "./StepClock";
import { applyHeldOutcome } from "./heldRow";
import { hasNoStepsBody, inStepsWords } from "./stepsWords";
import { useHeldAnswersStore } from "../ApprovalQueue/heldAnswersStore";
import {
  type ChainRow,
  getAskedQuestions,
  getChainHeading,
  isLiftedSetupRow,
  isToolCallPending,
  markSupersededSubSessionRows,
  toChainRow,
} from "./helpers";
import { SwapText } from "./SwapText";
import { ToolResult } from "./ToolResult";
import { duration, ease } from "@/components/styles/motion";

const COLLAPSED_WINDOW = 2;

/** Answers to a pending clarifying question go out under that question's own
 *  rule (see getPendingQuestions), never the chain's latest-answer gate. */
function answersAQuestion(entry: ChainActionEntry) {
  return entry.questions !== undefined;
}

async function sendOnce(
  sending: { current: boolean },
  entries: ChainActionEntry[],
  sendReply: (message: string) => void,
  canStillSend: () => boolean,
) {
  if (sending.current || !buildChainReply(entries)) return;
  sending.current = true;
  try {
    await Promise.all(entries.map((entry) => entry.beforeSend?.()));
    // A new message may have arrived while the picks were saved, leaving
    // this chain in an earlier answer, whose cards send nothing.
    const stillLatest = canStillSend();
    const sent = entries.filter(
      (entry) => stillLatest || answersAQuestion(entry),
    );
    const message = buildChainReply(sent);
    if (!message) return;
    sent.forEach((entry) => entry.onSent?.());
    sendReply(message);
  } finally {
    sending.current = false;
  }
}

interface Props {
  parts: MessagePart[];
  isStreaming: boolean;
  /** Public share viewer: the chain renders as the owner saw it, but setup
   *  cards and Proceed are the owner's work — a reader gets no Connect
   *  prompt and no way to send a follow-up turn. */
  readOnly?: boolean;
  /** The chain belongs to the newest answer. Only its cards send: an
   *  earlier answer's step has already run or been passed over, and a send
   *  from it would ask Otto to run that step again. So an earlier answer's
   *  cards offer no Proceed, though an account picked on one is still saved
   *  for the chat (see SetupRequirementsCard). Answering a pending question
   *  is not gated by this. The default is for direct renders only; the
   *  transcript always passes it. */
  isLatestAnswer?: boolean;
}

export function ToolChain({
  parts,
  isStreaming,
  readOnly = false,
  isLatestAnswer = true,
}: Props) {
  const [manualExpanded, setManualExpanded] = useState<boolean | null>(null);
  // Rows the user opened, not rows that opened themselves. The collapsed
  // window only shows the newest rows, and a row that slides out unmounts
  // and forgets it was open, so these stay on screen until closed.
  const [userOpenedKeys, setUserOpenedKeys] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  function setUserOpened(key: string, isOpen: boolean) {
    setUserOpenedKeys((prev) => {
      if (prev.has(key) === isOpen) return prev;
      const next = new Set(prev);
      if (isOpen) next.add(key);
      else next.delete(key);
      return next;
    });
  }
  const panelId = useId();
  const reducedMotion = useReducedMotion();

  const pendingQuestions = useContext(PendingQuestionsContext);
  const answeredQuestions = useContext(AnsweredQuestionsContext);
  const heldOutcomes = useContext(HeldOutcomesContext);
  const { tasksOn } = useContext(ChatCopyContext);
  const heldAnswers = useHeldAnswersStore((state) => state.answers);
  const { onSend } = useCopilotChatActions();
  const organizationId = useChatUsageOrganization();
  // The ref latches against a double effect run; the state re-renders Proceed.
  const autoSentRef = useRef(false);
  const sendingRef = useRef(false);
  const [autoSent, setAutoSent] = useState(false);

  // Action cards (credential setup, clarifying questions) register here
  // instead of rendering their own Proceed/Answer buttons — the chain
  // renders one Proceed that sends everything as a single message.
  // Keyed by the registering component, not the card id (see ChainActions).
  const [registrations, setRegistrations] = useState<
    ReadonlyMap<string, ChainActionEntry>
  >(new Map());
  const canSend = !readOnly && isLatestAnswer;
  // Kept as memos with the compiler on: the cards' register effects depend on
  // this context value, and re-running them would re-register every card.
  // `canSend` only changes with `readOnly`, or when the chain's answer stops
  // being the newest.
  const register = useCallback((owner: string, entry: ChainActionEntry) => {
    setRegistrations((prev) => {
      const next = new Map(prev);
      next.set(owner, entry);
      return next;
    });
  }, []);
  const unregister = useCallback((owner: string) => {
    setRegistrations((prev) => {
      if (!prev.has(owner)) return prev;
      const next = new Map(prev);
      next.delete(owner);
      return next;
    });
  }, []);
  const chainActions = useMemo(
    () => ({ register, unregister, canSend }),
    [register, unregister, canSend],
  );

  const pendingActions = uniqueChainEntries(registrations);
  const connectorRequests = pendingActions
    .map((entry) => entry.connectors)
    .filter((request) => request !== undefined);
  const mcpRequests = pendingActions
    .map((entry) => entry.mcp)
    .filter((request) => request !== undefined);
  const inputRequests = pendingActions
    .map((entry) => entry.inputs)
    .filter((request) => request !== undefined);
  const questionRequests = pendingActions
    .map((entry) => entry.questions)
    .filter((request) => request !== undefined);
  const needsManualProceed = pendingActions.some(
    (entry) => entry.manualProceed,
  );
  const hasCardWork =
    connectorRequests.length > 0 ||
    mcpRequests.length > 0 ||
    inputRequests.length > 0 ||
    questionRequests.length > 0;
  const allActionsReady =
    pendingActions.length > 0 && pendingActions.every((entry) => entry.ready);
  // One tool can need several accounts. The turn goes out once, when every
  // card in the chain is satisfied — otherwise connecting the first provider
  // sends while the rest of the rows are still visibly unconnected.
  const justConnectedHere = pendingActions.some((entry) => entry.justConnected);
  // A tool still awaiting its result may yet add a card to this chain, and the
  // send is once-only — spending it now leaves that card unsendable. A stopped
  // stream owes no more results, however its calls ended.
  const awaitingToolResult = isStreaming && parts.some(isToolCallPending);
  const canAutoSend =
    canSend &&
    !awaitingToolResult &&
    !autoSent &&
    allActionsReady &&
    !needsManualProceed &&
    justConnectedHere;
  // Nothing to sign in to and nothing to fill in: without a button this card
  // has no way forward at all — a card that lands after the send is spent
  // included. Only asks that build a message qualify — an MCP row builds one
  // only right after its own sign-in, so an already connected one would be a
  // button that does nothing.
  const offerProceed =
    canSend &&
    !awaitingToolResult &&
    !canAutoSend &&
    allActionsReady &&
    (connectorRequests.length > 0 ||
      inputRequests.length > 0 ||
      pendingActions.some((entry) => entry.mcp && entry.justConnected));

  // The cards are already gone by the time a send can fail — the user's
  // message is appended optimistically and the chat's error banner offers
  // Retry — so the failure only needs to be said out loud, and the toast
  // points at the thread rather than the composer.
  function sendReply(message: string) {
    void Promise.resolve(onSend(message)).catch((error: unknown) =>
      toastSendFailure({
        title: "Couldn't send message",
        error,
        recovery: "it is still in the thread, use Retry to send it again",
        paywallRecovery:
          "it is still in the thread, use Retry once you have a plan",
        organizationId,
      }),
    );
  }

  // Read after beforeSend's await, so it sees the chain as it is then.
  const canStillSend = useStableCallback(() => canSend);
  // Proceed stays clickable while beforeSend runs, and a second click would
  // send the same reply again. The ref is set before the first await, so the
  // second click sees it in time.
  function sendAfter(entries: ChainActionEntry[]) {
    return sendOnce(sendingRef, entries, sendReply, canStillSend);
  }

  const autoSendOnce = useStableCallback(() => {
    if (!canAutoSend || autoSentRef.current) return;
    autoSentRef.current = true;
    setAutoSent(true);
    void sendAfter(pendingActions);
  });
  // pendingActions is rebuilt every render; the ref makes this once-per-chain.
  useEffect(
    function sendOnceEveryCardIsSatisfied() {
      autoSendOnce();
    },
    [canAutoSend],
  );

  useCredentialFailureCounters({ entries: registrations });

  // Kept as a memo: the compiler folds this into the scope of everything
  // rendered below the early return, so without it the rows would be rebuilt
  // whenever the chain expands, starts or stops streaming, or a card
  // registers.
  const rows = useMemo(
    () =>
      markSupersededSubSessionRows(
        parts
          .map((part, i) => toChainRow(part, i, tasksOn))
          .filter((row): row is ChainRow => row !== null)
          .map((row) =>
            applyHeldOutcome(row, heldOutcomes, heldAnswers, tasksOn),
          )
          .map((row) => inStepsWords(row, tasksOn))
          // Unanswered clarifying questions and setup cards render their work
          // in the card below the chain — their rows are lifted out of view.
          .map((row) =>
            pendingQuestions?.callIds.includes(row.key)
              ? { ...row, requiresAction: true, lifted: true }
              : isLiftedSetupRow(row)
                ? { ...row, lifted: true }
                : row,
          ),
      ),
    [parts, pendingQuestions, heldOutcomes, heldAnswers, tasksOn],
  );
  useNoteRunningSteps(rows);
  if (rows.length === 0) return null;

  const askedRecords = rows.flatMap((row) => {
    const questions = getAskedQuestions(row);
    if (questions.length === 0) return [];
    const answers = answeredQuestions.get(row.key);
    return [
      {
        key: row.key,
        items: questions.map((q) => ({
          key: q.keyword,
          question: q.question,
          answer: answers?.get(q.keyword),
        })),
      },
    ];
  });
  // With tasks on, the to-do list's row is left out: the task card is the
  // chat's one place its steps show, and the heading still names it.
  const shownRows = rows.filter(
    (row) =>
      !row.lifted &&
      !askedRecords.some((record) => record.key === row.key) &&
      !hasNoStepsBody(row, tasksOn),
  );
  const liftedRows = rows.filter((row) => row.lifted);

  const expanded = manualExpanded === true;
  const heading = getChainHeading(rows, isStreaming && !expanded, tasksOn);
  const hasError = rows.some((row) => row.state === "error");
  const hasRequiredAction = shownRows.some((row) => row.requiresAction);
  // Auto-open only while streaming; once the chain finishes (or on reload)
  // it collapses back to the heading, leaving just the action rows on
  // screen. A manual toggle overrides either direction and sticks.
  const open = manualExpanded ?? isStreaming;
  const windowMode = isStreaming && !expanded && !hasRequiredAction;
  // Action-required cards (credential setup etc.) stay on screen by default:
  // a chain that has collapsed on its own still shows its action rows. An
  // explicit collapse from the user closes them like any other row.
  const actionOnly = !open && hasRequiredAction && manualExpanded !== false;
  const panelOpen = open || actionOnly;
  // Rows stay mounted while closed so the 0fr collapse can animate — but
  // only the streaming window's rows, plus rows the user opened that still
  // have a card (one a later poll took over has no toggle to close it).
  // Mounting the full list the moment the stream ends would flood the
  // collapsing panel with entering rows; the rest mount when the user
  // actually expands.
  const visible = actionOnly
    ? shownRows.filter((row) => row.requiresAction)
    : windowMode || !panelOpen
      ? shownRows.filter(
          (row, i) =>
            i >= shownRows.length - COLLAPSED_WINDOW ||
            (userOpenedKeys.has(row.key) && rowHasContent(row, tasksOn)),
        )
      : shownRows;

  // A finished chain closes with a "Done" step, so the rail always ends on
  // a resolved node instead of trailing off the last tool. An errored or
  // still-running chain has no such ending.
  const showDone = !isStreaming && !hasError && !windowMode && panelOpen;

  // Proceed sends the combined reply of every READY card as one message,
  // and their onSent callbacks fire at that moment. Unready cards (e.g. an
  // unconnected MCP server) are left out instead of blocking the ready ones.
  // In an earlier answer only a pending question's answers go.
  function handleProceed() {
    void sendAfter(
      pendingActions.filter(
        (entry) => entry.ready && (canSend || answersAQuestion(entry)),
      ),
    );
  }

  return (
    <LazyMotion features={domAnimation} strict>
      <div className="my-2">
        {shownRows.length > 0 && (
          <>
            <button
              type="button"
              onClick={() => setManualExpanded(!open)}
              aria-expanded={panelOpen}
              aria-controls={panelId}
              className="group/chain -mx-2 flex w-fit max-w-full items-center gap-1.5 rounded-lg px-2 py-1 text-left transition-colors duration-100 hover:bg-surface-hover"
            >
              <SwapText
                text={heading}
                shimmer={isStreaming && !expanded}
                className={
                  "min-w-0 text-body font-normal " +
                  (hasError && !isStreaming
                    ? "text-error"
                    : "text-foreground-body")
                }
              />
              <Icon
                icon={ArrowDown01Icon}
                size={12}
                className={
                  "shrink-0 text-foreground-subtle transition-transform duration-300 ease-out-quint " +
                  (open ? "rotate-180" : "")
                }
              />
            </button>
            <div className={ACCORDION_PANEL + " " + accordionState(panelOpen)}>
              <div
                id={panelId}
                aria-hidden={!panelOpen}
                inert={!panelOpen || undefined}
                className="min-h-0 overflow-hidden"
              >
                <div
                  className={
                    "flex flex-col pt-2.5 pl-0.5" +
                    (panelOpen && !windowMode ? " " + PANEL_REVEAL : "")
                  }
                >
                  <AnimatePresence mode="popLayout">
                    {visible.map((row, i) => {
                      // While streaming the window slides on every tool, so
                      // rows enter without stagger and leave quickly — the
                      // stagger is for the settled list revealed on expand.
                      // Post-stream mounts (manual expand) skip per-row
                      // animation entirely; PANEL_REVEAL fades the panel.
                      const stagger =
                        reducedMotion || windowMode
                          ? 0
                          : Math.min(i, 6) * 0.035;
                      const animateIn = !reducedMotion && isStreaming;
                      return (
                        <m.div
                          key={row.key}
                          layout={!reducedMotion}
                          initial={
                            animateIn
                              ? { opacity: 0, y: 8, scale: 0.985 }
                              : false
                          }
                          animate={{ opacity: 1, y: 0, scale: 1 }}
                          exit={
                            reducedMotion
                              ? undefined
                              : {
                                  opacity: 0,
                                  y: -6,
                                  scale: 0.985,
                                  transition: {
                                    duration: duration.instant,
                                    ease: ease.glide,
                                  },
                                }
                          }
                          transition={{
                            opacity: {
                              duration: reducedMotion ? 0 : duration.base,
                              delay: stagger,
                              ease: ease.glide,
                            },
                            y: {
                              duration: reducedMotion ? 0 : duration.base,
                              delay: stagger,
                              ease: ease.glide,
                            },
                            scale: {
                              duration: reducedMotion ? 0 : duration.base,
                              delay: stagger,
                              ease: ease.glide,
                            },
                            layout: {
                              duration: reducedMotion ? 0 : duration.base,
                              ease: ease.glide,
                            },
                          }}
                        >
                          <ChainActionsContext.Provider value={chainActions}>
                            <ChainRowView
                              row={row}
                              isLast={i === visible.length - 1 && !showDone}
                              readOnly={readOnly}
                              userOpened={userOpenedKeys.has(row.key)}
                              onToggle={(isOpen) =>
                                setUserOpened(row.key, isOpen)
                              }
                            />
                          </ChainActionsContext.Provider>
                        </m.div>
                      );
                    })}
                  </AnimatePresence>
                  {showDone && (
                    <div className="flex items-stretch gap-2.5">
                      <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
                        <Icon icon={Tick02Icon} size={14} tone="secondary" />
                      </div>
                      <div className="flex h-7 items-center text-body text-foreground-secondary">
                        Done
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </>
        )}

        {/* Questions the user has moved past stay where their card was,
            with the answers given, instead of folding away with the chain. */}
        {askedRecords.length > 0 && (
          <div className="mt-1 flex flex-col gap-2">
            {askedRecords.map((record) => (
              <AnsweredQuestions key={record.key} items={record.items} />
            ))}
          </div>
        )}

        {/* Lifted rows render off-screen: their cards must stay mounted so
            the ChainActionCard below keeps its registrations. A read-only
            transcript has no card to feed, so they stay unmounted. */}
        {!readOnly && liftedRows.length > 0 && (
          <div className="hidden">
            <ChainActionsContext.Provider value={chainActions}>
              {liftedRows.map((row) => (
                <ToolResult key={row.key} row={row} />
              ))}
            </ChainActionsContext.Provider>
          </div>
        )}

        {/* Lifted out of the rows: connecting, filling inputs and answering
            questions are the user's own work, so every card's asks merge into
            one card under the chain that stays put when it collapses. */}
        {!readOnly && hasCardWork && (
          <ChainActionCard
            connectors={connectorRequests}
            mcp={mcpRequests}
            inputs={inputRequests}
            questions={questionRequests}
            manualProceed={needsManualProceed || offerProceed}
            canProceed={canSend}
            isReady={allActionsReady}
            onProceed={handleProceed}
          />
        )}

        {/* Cards with nothing to connect, fill in or answer (confirm-only)
            still need somewhere to send from. An earlier answer's send
            nothing, so they get no step at all. */}
        {canSend && pendingActions.length > 0 && !hasCardWork && (
          <div className="mt-1 flex flex-col items-start gap-2">
            <span className="flex items-center gap-1.5 text-body text-foreground-secondary">
              <Icon icon={SentIcon} size={16} tone="subtle" />
              {allActionsReady
                ? "Everything's filled in"
                : "Complete the steps above to continue"}
            </span>
            <Button
              variant="primary"
              size="small"
              disabled={!allActionsReady}
              onClick={handleProceed}
            >
              Proceed
            </Button>
          </div>
        )}
      </div>
    </LazyMotion>
  );
}
