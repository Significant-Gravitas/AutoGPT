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
import type { ReactNode } from "react";
import { finishFailureCopy, type StartFailure } from "../helpers";
import { CoverageMeter } from "./Endings/components/CoverageMeter";
import { type EndingData, InterviewEnding } from "./Endings/InterviewEnding";
import {
  coveredCount,
  type EndingArm,
  METER_TOPICS,
  type ProfileEdits,
} from "./Endings/helpers";

type ChatProps = React.ComponentProps<typeof ChatMessagesContainer>;

interface Props {
  sessionId: string;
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
  ending: {
    arm: EndingArm | null;
    data: EndingData;
    isSettled: boolean;
    // The interview is over and the read of what it heard has not answered:
    // its ending waits, and no plain way on shows meanwhile.
    isDetailsPending?: boolean;
  };
  // The way to do the interview over, under its ending.
  startOver: ReactNode;
  // The ending's button, and any failure of it, are in the panel beside
  // the chat: the footer keeps only the way to start over.
  endsBeside?: boolean;
  onSend: (message: string) => Promise<void>;
  onStop: () => void;
  onFinish: (edits?: ProfileEdits | null) => Promise<void>;
  // The ending's edits could not be saved: the way on without them.
  onLeaveWithoutChanges?: () => void;
}

export function InterviewChat({
  sessionId,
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
  ending,
  startOver,
  endsBeside = false,
  onSend,
  onStop,
  onFinish,
  onLeaveWithoutChanges,
}: Props) {
  const isMeter = ending.arm === "06-coverage-ring";
  const covered = ending.data.details?.topics ?? [];
  // Everything is covered: finishing is the way on, so it leads.
  const isAllCovered =
    isMeter && !isOver && coveredCount(covered) === METER_TOPICS.length;
  const isMeterLink = isMeter && !isAllCovered;
  const finishButton = canFinishEarly && (
    <Button
      variant={isAllCovered ? "primary" : isMeterLink ? "link" : "secondary"}
      size={isMeterLink ? "inline-xs" : "small"}
      className={cn(
        isMeterLink && "min-h-11 min-w-11 shrink-0 justify-end",
        isAllCovered && "shrink-0",
      )}
      loading={isLeaving}
      disabled={isLeaving}
      onClick={() => void onFinish()}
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
          "flex h-[calc(100dvh-12rem)] max-h-[40rem] min-h-[20rem] w-full flex-col overflow-hidden rounded-xl border border-border-base bg-surface lg:h-[60vh]",
          HIDDEN_FROM_REPLAY,
        )}
      >
        <div className="flex min-h-0 flex-1 flex-col">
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
                queuedMessages={queuedMessages}
                isTurnSettling={isTurnSettling}
                variant="compact"
                // The step's heading names Otto; a chip floating over the top
                // of a card this small would cover the transcript's first line.
                showThreadHeader={false}
              />
            </MessageFootersContext>
          </InterviewSurfaceContext>
        </div>
        <div className="flex shrink-0 flex-col gap-2 border-t border-separator px-3 py-3">
          {isMeter ? (
            <CoverageMeter
              covered={covered}
              isOver={isOver}
              action={isOver ? startOver : finishButton}
            />
          ) : null}
          {isOver && isMeter ? (
            <Button
              variant="primary"
              size="large"
              className="w-full"
              loading={isLeaving}
              disabled={isLeaving}
              onClick={() => void onFinish()}
            >
              Done, build my team
            </Button>
          ) : isOver ? (
            // One element for every way the ending shows under the chat, so
            // Start over keeps its place, and whether it is open, as the
            // ending's details come in.
            <div className="flex justify-center">
              <InterviewEnding
                arm={endsBeside ? null : ending.arm}
                data={ending.data}
                isLeaving={isLeaving}
                isSettled={ending.isSettled}
                startOver={startOver}
                onConfirm={(edits) => void onFinish(edits)}
                onLeaveWithoutChanges={
                  endsBeside ? undefined : onLeaveWithoutChanges
                }
                fallback={
                  endsBeside || ending.isDetailsPending ? null : (
                    <Button
                      variant="primary"
                      size="large"
                      loading={isLeaving}
                      disabled={isLeaving}
                      onClick={() => void onFinish()}
                    >
                      Meet your team
                    </Button>
                  )
                }
              />
            </div>
          ) : (
            <div className="flex items-end gap-2">
              <div className="min-w-0 flex-1">
                <ChatInput
                  inputId="onboarding-interview-input"
                  onSend={onSend}
                  disabled={isLeaving}
                  isStreaming={isTurnRunning}
                  isTurnStarting={status === "submitted"}
                  onStop={onStop}
                  onEnqueue={onSend}
                  placeholder="Type your answer…"
                  hasSession={true}
                  variant="compact"
                  textOnly
                />
              </div>
              {!isMeter && finishButton}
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
