"use client";

import { ChatInput } from "@/app/(platform)/copilot/components/ChatInput/ChatInput";
import { ChatMessagesContainer } from "@/app/(platform)/copilot/components/ChatMessagesContainer/ChatMessagesContainer";
import { InterviewSurfaceContext } from "@/app/(platform)/copilot/components/ChatMessagesContainer/InterviewSurfaceContext";
import { MessageFootersContext } from "@/app/(platform)/copilot/components/ChatMessagesContainer/MessageFootersContext";
import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import { useExpertsLabels } from "@/services/experts/experts-label";
import type { ReactNode } from "react";
import { finishFailureCopy, type StartFailure } from "../helpers";
import { CoverageMeter } from "./Endings/components/CoverageMeter";
import { coveredCount, METER_TOPICS } from "./Endings/helpers";

type ChatProps = React.ComponentProps<typeof ChatMessagesContainer>;

interface Props {
  draftKey: string;
  // Null until the server has opened the interview; Otto's question shows.
  sessionId: string | null;
  // An answer can be typed and not yet sent.
  isSendHeld: boolean;
  messages: ChatProps["messages"];
  status: ChatProps["status"];
  error: ChatProps["error"];
  queuedMessages: ChatProps["queuedMessages"];
  isHydrating: boolean;
  isTurnSettling: boolean;
  isTurnRunning: boolean;
  isOver: boolean;
  canFinishEarly: boolean;
  isLeaving: boolean;
  finishFailure: StartFailure | null;
  // A phone or small tablet, where an on-screen keyboard takes half the
  // height: what Otto asked sits right above the text box.
  isNarrow: boolean;
  // Above the text box on a narrow screen while the interview runs: the
  // topics covered.
  meter: string[] | null;
  // The interview is over and the read of what it heard has not answered:
  // its ending waits, and no plain way on shows meanwhile.
  isDetailsPending: boolean;
  // The way to do the interview over, under its ending.
  startOver: ReactNode;
  // The ending's button, and any failure of it, are in the profile panel:
  // the footer keeps only the way to start over.
  endsBeside: boolean;
  onSend: (message: string) => Promise<void>;
  onStop: () => void;
  // "I'm done": the interview's ending shows, and the person goes on from it.
  onAskToFinish: () => void;
  onFinish: () => Promise<void>;
}

export function InterviewChat({
  draftKey,
  sessionId,
  isSendHeld,
  messages,
  status,
  error,
  queuedMessages,
  isHydrating,
  isTurnSettling,
  isTurnRunning,
  isOver,
  canFinishEarly,
  isLeaving,
  finishFailure,
  isNarrow,
  meter,
  isDetailsPending,
  startOver,
  endsBeside,
  onSend,
  onStop,
  onAskToFinish,
  onFinish,
}: Props) {
  const expertsLabels = useExpertsLabels();
  // Everything is covered: finishing is the way on, so it leads.
  const isAllCovered = !!meter && coveredCount(meter) === METER_TOPICS.length;
  const isMeterLink = !!meter && !isAllCovered;
  const finishButton = canFinishEarly && (
    <Button
      variant={isAllCovered ? "primary" : isMeterLink ? "link" : "secondary"}
      size={isMeterLink ? "inline-xs" : "small"}
      className={cn(
        isMeterLink && "min-h-11 min-w-11 shrink-0 justify-end",
        isAllCovered && "shrink-0",
      )}
      disabled={isLeaving}
      onClick={onAskToFinish}
    >
      I&apos;m done
    </Button>
  );
  return (
    <CopilotChatActionsProvider onSend={onSend}>
      <div
        role="region"
        aria-label="Interview with Otto"
        className={cn(
          // The least height gives way too once a keyboard has shrunk the
          // page, so the text box and its Send stay above the keyboard, down
          // to what the text box itself needs.
          "flex h-[calc(100dvh-12rem)] max-h-[40rem] min-h-[clamp(11rem,calc(100dvh-5rem),20rem)] w-full flex-col overflow-hidden rounded-xl border border-border-base bg-surface lg:h-[60vh]",
          HIDDEN_FROM_REPLAY,
        )}
      >
        <div
          className={cn(
            "flex min-h-0 flex-1 flex-col",
            // Otto's question is there at once and holds still while the
            // server's copy of the chat takes its place.
            !messages.some((message) => message.role === "user") &&
              "[&_.is-assistant]:animate-none [&_[role=log]]:opacity-100 [&_[role=log]]:transition-none",
          )}
        >
          <InterviewSurfaceContext value={true}>
            {/* The interview is no chat of its own: no message shows its
                time, copy, feedback or read-aloud footer. */}
            <MessageFootersContext value={false}>
              <ChatMessagesContainer
                messages={messages}
                status={status}
                error={error}
                isLoading={isHydrating}
                sessionID={sessionId}
                // The interview runs in the person's own organization.
                organizationId={null}
                teamId={null}
                queuedMessages={queuedMessages}
                isTurnSettling={isTurnSettling}
                variant="compact"
                // The step's heading names Otto; a chip floating over the top
                // of a card this small would cover the transcript's first line.
                showThreadHeader={false}
                alignBottom={isNarrow}
              />
            </MessageFootersContext>
          </InterviewSurfaceContext>
        </div>
        <div className="flex shrink-0 flex-col gap-2 border-t border-separator px-3 py-3">
          {meter && (
            <CoverageMeter
              covered={meter}
              isOver={false}
              action={finishButton}
            />
          )}
          {isOver ? (
            // One element for every way the ending shows under the chat, so
            // Start over keeps its place, and whether it is open, as the
            // ending's details come in.
            <div className="flex w-full flex-col items-center gap-3">
              {!endsBeside && (!isDetailsPending || isLeaving) && (
                <Button
                  variant="primary"
                  size="large"
                  loading={isLeaving}
                  disabled={isLeaving}
                  onClick={() => void onFinish()}
                >
                  {expertsLabels.meetButton}
                </Button>
              )}
              {startOver}
            </div>
          ) : (
            <div className="flex items-end gap-2">
              <div className="min-w-0 flex-1">
                <ChatInput
                  draftKey={draftKey}
                  inputId="onboarding-interview-input"
                  onSend={onSend}
                  disabled={isLeaving}
                  sendDisabled={isSendHeld}
                  isStreaming={isTurnRunning}
                  isTurnStarting={status === "submitted"}
                  onStop={onStop}
                  onEnqueue={onSend}
                  placeholder="Type your answer…"
                  hasSession={true}
                  sessionId={sessionId}
                  variant="compact"
                  textOnly
                  submitOnTouchEnter
                />
              </div>
              {!meter && finishButton}
            </div>
          )}
          {finishFailure && !(isOver && endsBeside) && (
            <Text variant="small" tone="error" role="alert">
              {finishFailureCopy(finishFailure)}
            </Text>
          )}
        </div>
      </div>
    </CopilotChatActionsProvider>
  );
}
