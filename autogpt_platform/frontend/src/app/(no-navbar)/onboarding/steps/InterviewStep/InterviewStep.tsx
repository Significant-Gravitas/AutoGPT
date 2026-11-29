"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { MicBlockedNotice } from "../BrainDumpStep/components/MicBlockedNotice";
import { SkipButton } from "../BrainDumpStep/components/SkipButton";
import { InterviewChat } from "./components/InterviewChat";
import { EndingPicker } from "./components/Endings/components/EndingPicker";
import { LiveEnding } from "./components/Endings/components/LiveEnding";
import { PanelFailure } from "./components/Endings/components/PanelFailure";
import { SidePanel } from "./components/Endings/components/SidePanel";
import { endsInPanel } from "./components/Endings/helpers";
import { StartOver } from "./components/Endings/components/StartOver";
import { VoiceCall } from "./components/VoiceCall/VoiceCall";
import { startFailureCopy } from "./helpers";
import { useInterviewStep } from "./useInterviewStep";

export function InterviewStep() {
  const interview = useInterviewStep();
  const isMeter = interview.typedEnding.arm === "06-coverage-ring";
  const panel = interview.panel;
  const isPanelShowing = !!panel && interview.isChatShowing;
  const leaveWithoutChanges = interview.canLeaveWithoutChanges
    ? () => void interview.leaveWithoutChanges()
    : undefined;

  const chat = interview.sessionId ? (
    <InterviewChat
      sessionId={interview.sessionId}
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
      ending={interview.typedEnding}
      endsBeside={endsInPanel(panel?.state ?? null)}
      startOver={
        <StartOver
          canCall={interview.typedStartOver.canCall}
          hasKept={interview.typedStartOver.hasKept}
          isDisabled={
            interview.isLeaving || interview.typedStartOver.isStartingOver
          }
          failure={interview.typedStartOver.failure}
          isInline={isMeter}
          onOpen={interview.typedStartOver.onOpen}
          onCallAgain={interview.typedStartOver.onCallAgain}
          onTypeInstead={interview.typedStartOver.onTypeInstead}
        />
      }
      onSend={interview.onSend}
      onStop={interview.stop}
      onFinish={interview.finish}
      onLeaveWithoutChanges={leaveWithoutChanges}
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
        )}
      >
        <div
          className={cn(
            "flex flex-col items-center gap-2 text-center",
            // A phone gives the typed chat the height; screen readers keep
            // the heading.
            interview.isChatShowing && "max-lg:sr-only",
          )}
        >
          <Text variant="h3">Tell Otto about your work</Text>
          <Text variant="body" tone="muted">
            A few quick questions, so your team starts on what matters to you.
          </Text>
        </div>

        {interview.mode === "choose" || interview.mode === "talk" ? (
          <VoiceCall call={interview.voice} />
        ) : (
          <>
            {interview.isEndingPickerOn && !interview.isOver && (
              <EndingPicker mode="text" onPick={interview.repickEnding} />
            )}
            {!interview.isOver && interview.sessionId && !panel && (
              <LiveEnding
                arm={interview.liveEnding.arm}
                details={interview.liveEnding.details}
              />
            )}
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
            ) : interview.sessionId && panel ? (
              <div className="flex w-full items-stretch justify-center gap-6">
                <div className="max-w-[40rem] min-w-0 flex-1">{chat}</div>
                {/* Out of the row's flow, so the chat never moves when the
                    panel's content changes, and no taller than the chat. */}
                <div className="relative w-[336px] shrink-0">
                  <div className="absolute inset-x-0 top-0 max-h-full overflow-y-auto">
                    <SidePanel
                      state={panel.state}
                      details={panel.details}
                      readAt={panel.readAt}
                      isLeaving={interview.isLeaving}
                      onConfirm={(corrections) =>
                        void interview.finish(corrections)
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
              </div>
            ) : interview.sessionId ? (
              chat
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
