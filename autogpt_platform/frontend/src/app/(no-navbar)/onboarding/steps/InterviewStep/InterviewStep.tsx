"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { MicBlockedNotice } from "../BrainDumpStep/components/MicBlockedNotice";
import { SkipButton } from "../BrainDumpStep/components/SkipButton";
import { InterviewChat } from "./components/InterviewChat";
import { PanelFailure } from "./components/Endings/components/PanelFailure";
import { SidePanel } from "./components/Endings/components/SidePanel";
import { endsInPanel } from "./components/Endings/helpers";
import { StartOver } from "./components/Endings/components/StartOver";
import { isOnCallPhase } from "./components/VoiceCall/helpers";
import { VoiceCall } from "./components/VoiceCall/VoiceCall";
import { startFailureCopy } from "./helpers";
import { useInterviewStep } from "./useInterviewStep";

export function InterviewStep() {
  const interview = useInterviewStep();
  const panel = interview.panel;
  const isCallTalking =
    interview.mode === "choose" || interview.mode === "talk";
  const isOnCall = isCallTalking && isOnCallPhase(interview.voice.phase);
  const isPanelShowing =
    (!!panel && interview.isChatShowing) ||
    (isCallTalking && !!interview.callProgress.panel);
  const leaveWithoutChanges = interview.canLeaveWithoutChanges
    ? () => void interview.leaveWithoutChanges()
    : undefined;

  const hasChat = !!interview.sessionId || interview.isOpening;
  const chat = hasChat ? (
    <InterviewChat
      draftKey={interview.draftKey}
      sessionId={interview.sessionId}
      isSendHeld={interview.isSendHeld}
      messages={interview.messages}
      status={interview.status}
      error={interview.error}
      queuedMessages={interview.queuedMessages}
      isHydrating={interview.isHydrating}
      isTurnSettling={interview.isTurnSettling}
      isTurnRunning={interview.isTurnRunning}
      isOver={interview.isOver}
      canFinishEarly={interview.canFinishEarly}
      isLeaving={interview.isLeaving}
      finishFailure={interview.finishFailure}
      isNarrow={interview.isNarrow}
      meter={interview.meter}
      isDetailsPending={interview.isDetailsPending}
      endsBeside={endsInPanel(panel?.state ?? null)}
      startOver={
        interview.keepGoing ? (
          <Button
            variant="link"
            size="small"
            disabled={interview.isLeaving}
            onClick={interview.keepGoing}
          >
            Keep going
          </Button>
        ) : (
          <StartOver
            canCall={interview.typedStartOver.canCall}
            hasKept={interview.typedStartOver.hasKept}
            isDisabled={
              interview.isLeaving || interview.typedStartOver.isStartingOver
            }
            failure={interview.typedStartOver.failure}
            note={interview.typedStartOver.note}
            onOpen={interview.typedStartOver.onOpen}
            onCallAgain={interview.typedStartOver.onCallAgain}
            onTypeInstead={interview.typedStartOver.onTypeInstead}
          />
        )
      }
      onSend={interview.onSend}
      onStop={interview.stop}
      onAskToFinish={interview.askToFinish}
      onFinish={interview.finish}
    />
  ) : null;

  return (
    <>
      {interview.canSkip && (
        <SkipButton
          isHidden={false}
          isProcessing={interview.isLeaving}
          onSkip={interview.skip}
        />
      )}

      <div
        className={cn(
          "flex w-full max-w-2xl flex-col items-center gap-6 px-4",
          isPanelShowing && "lg:max-w-[64.5rem]",
          // A call in progress fits the window under the page's padding, so
          // its buttons never fall below the fold.
          isOnCall && "h-[calc(100svh-6rem)]",
        )}
      >
        <div
          className={cn(
            "flex flex-col items-center gap-2 text-center",
            // A phone gives the typed chat, or the call, the height; screen
            // readers keep the heading.
            (interview.isChatShowing || isOnCall) && "max-lg:sr-only",
          )}
        >
          <Text variant="h3">Tell Otto about your work</Text>
          <Text variant="body" tone="muted">
            A few quick questions, so your team starts on what matters to you.
          </Text>
        </div>

        {isCallTalking ? (
          <VoiceCall call={interview.voice} progress={interview.callProgress} />
        ) : (
          <>
            <MicBlockedNotice
              isBlocked={interview.isMicBlocked}
              isUnavailable={interview.isMicUnavailable}
              permission={interview.micPermission}
              onRetry={() => void interview.retryMicrophone()}
            />
            {interview.startFailure ? (
              <div
                role="alert"
                className="flex flex-col items-center gap-3 text-center"
              >
                <Text variant="body">
                  {startFailureCopy(interview.startFailure)}
                </Text>
                <Button
                  variant="secondary"
                  size="small"
                  onClick={() => void interview.retryStart()}
                >
                  Try again
                </Button>
              </div>
            ) : hasChat ? (
              // The chat keeps one place in the tree at every width, so
              // crossing the breakpoint keeps what is typed in it; only the
              // panel and the row around it come and go.
              <div
                className={cn(
                  "w-full",
                  panel &&
                    "flex flex-col-reverse gap-6 lg:flex-row lg:items-stretch lg:justify-center",
                )}
              >
                <div
                  className={cn(
                    "w-full",
                    panel && "min-w-0 lg:max-w-[40rem] lg:flex-1",
                  )}
                >
                  {chat}
                </div>
                {panel && (
                  // Beside the chat, out of the row's flow, so the chat never
                  // moves when the panel's content changes, and no taller
                  // than the chat; above it on a narrow screen, where it
                  // shows once the interview is over.
                  <div className="relative w-full lg:w-[336px] lg:shrink-0">
                    <div className="flex flex-col lg:absolute lg:inset-x-0 lg:top-0 lg:max-h-full lg:overflow-y-auto">
                      <SidePanel
                        state={panel.state}
                        details={panel.details}
                        confirmed={panel.confirmed}
                        readAt={panel.readAt}
                        isLeaving={interview.isLeaving}
                        onConfirm={(edits, isConfirmed) =>
                          void interview.finish(edits, { isConfirmed })
                        }
                        footer={
                          <PanelFailure
                            failure={interview.finishFailure}
                            isLeaving={interview.isLeaving}
                            onLeaveWithoutChanges={leaveWithoutChanges}
                          />
                        }
                      />
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <Text variant="body" tone="muted" role="status">
                Starting your interview…
              </Text>
            )}
          </>
        )}
      </div>
    </>
  );
}
