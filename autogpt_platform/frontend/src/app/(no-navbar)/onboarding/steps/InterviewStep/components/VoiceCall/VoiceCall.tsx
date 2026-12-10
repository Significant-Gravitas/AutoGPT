"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { KeyboardIcon } from "@hugeicons/core-free-icons";
import { PrivacyNote } from "../../../BrainDumpStep/components/PrivacyNote";
import { CallAura } from "./components/CallAura";
import { CallButtons } from "./components/CallButtons";
import { CallCaptions } from "./components/CallCaptions";
import { CallChoice } from "./components/CallChoice";
import { CallEnded } from "./components/CallEnded";
import { CallFinishing } from "./components/CallFinishing";
import { CallInProgress } from "./components/CallInProgress";
import { CallStatusLine } from "./components/CallStatusLine";
import { MicCheck } from "./components/MicCheck";
import { CoverageMeter } from "../Endings/components/CoverageMeter";
import { PanelFailure } from "../Endings/components/PanelFailure";
import { SidePanel } from "../Endings/components/SidePanel";
import { StartOver } from "../Endings/components/StartOver";
import type { CallProgress } from "./helpers";
import {
  CALLS_SPENT_COPY,
  callStatusCopy,
  finishingOf,
  isReturnedEnding,
  isListeningShown,
  isOnCallPhase,
  isSettledEnding,
} from "./helpers";
import type { VoiceCallState } from "./useVoiceCall";

interface Props {
  call: VoiceCallState;
  progress: {
    // Beside the call on a wide screen: the profile filling in, then the
    // profile to confirm.
    panel: Exclude<CallProgress, null> | null;
    // Above the call's buttons on a narrow screen: the topics covered.
    meter: string[] | null;
  };
}

// The interview as a call: Otto, the captions, the time and turns left, what
// Otto has heard, and how it ended. The relay runs every limit; this screen
// only shows them.
export function VoiceCall({ call, progress }: Props) {
  if (call.phase === "checking") {
    return (
      <Text variant="body" tone="muted" role="status">
        One moment…
      </Text>
    );
  }
  const check = call.micCheck.status ? (
    <MicCheck
      status={call.micCheck.status}
      level={call.micCheck.level}
      onTryAgain={call.micCheck.tryAgain}
      onTypeInstead={() => void call.chooseTyping()}
      onCancel={call.micCheck.cancel}
    />
  ) : null;

  if (call.phase === "idle") {
    return (
      <CallChoice
        check={check}
        failure={call.startFailure}
        onTalk={call.chooseTalk}
        onTypeInstead={() => void call.chooseTyping()}
      />
    );
  }
  if (call.phase === "held" && call.held) {
    return (
      <CallInProgress
        held={call.held}
        onRejoin={call.rejoin}
        onEnd={call.endHeldCall}
      />
    );
  }

  const isOnCall = isOnCallPhase(call.phase);
  const status = callStatusCopy(call);
  const finishing = finishingOf(call);
  const panel = progress.panel;
  const leaveWithoutChanges = call.canLeaveWithoutChanges
    ? () => void call.leaveWithoutChanges()
    : undefined;

  return (
    // The call keeps one place in the tree at every width, so crossing the
    // breakpoint never remounts it; only the panel and the row around it
    // come and go. While the call runs it takes the height the step gives
    // it, so its buttons stay on screen and only the captions give way.
    <div
      className={cn(
        "w-full",
        isOnCall && "flex min-h-0 flex-1 flex-col",
        panel &&
          "flex flex-col-reverse gap-6 lg:flex-row lg:items-stretch lg:justify-center",
      )}
    >
      <div
        className={cn(
          "flex w-full flex-col items-center gap-5",
          isOnCall && "min-h-0 flex-1",
          panel && "min-w-0 lg:max-w-[40rem] lg:flex-1",
        )}
      >
        {/* Centred in the height the call has, until the captions fill it. */}
        <div className={cn(isOnCall && !panel && "mt-auto")}>
          <CallAura
            levels={call.levels}
            isActive={call.phase === "live"}
            isWorking={finishing !== null}
          />
        </div>

        {finishing && call.phase !== "ended" && (
          <CallFinishing
            headline={finishing.headline}
            stage={finishing.stage}
          />
        )}

        {status && (
          <CallStatusLine
            status={status}
            isListening={isListeningShown(call)}
          />
        )}

        {isOnCall && call.isHalfDuplex && (
          <Text variant="small" tone="muted" role="status" align="center">
            {
              "Otto can hear himself through your speakers, so he'll finish speaking before he listens. Headphones fix that."
            }
          </Text>
        )}

        {isOnCall && call.timeLeft && (
          <Text variant="small" tone="muted" tabular>
            {call.timeLeft}
          </Text>
        )}

        {/* Once the call has ended, what comes next leads, above the words. */}
        {call.phase === "ended" && call.ending && (
          <CallEnded
            check={check}
            ending={call.ending}
            endReason={call.endReason}
            canCall={!call.isVoiceSpent}
            isLeaving={call.isLeaving}
            finishFailure={call.finishFailure}
            endingData={{
              details: call.details,
              confirmed: isReturnedEnding(call.ending, call.isFreshEnding)
                ? call.confirmedProfile
                : null,
            }}
            endsBeside={panel === "confirm"}
            isSettled={isSettledEnding(
              call.ending,
              call.isFreshEnding,
              call.correctionsLeft,
            )}
            onConfirm={(edits, isConfirmed) =>
              void call.meetTeam(edits, { isConfirmed })
            }
            onLeaveWithoutChanges={leaveWithoutChanges}
            onMeetTeam={() => void call.meetTeam()}
            onRetry={() => void call.retryFinish()}
            onCallAgain={call.callAgain}
            onTypeInstead={() => void call.typeInstead()}
            onSkip={() => void call.skip()}
          />
        )}

        {call.phase === "ended" && call.ending && call.isVoiceSpent && (
          <Text variant="small" tone="secondary" role="status" align="center">
            {CALLS_SPENT_COPY}
          </Text>
        )}

        {finishing && call.phase === "ended" && (
          <CallFinishing headline={null} stage={finishing.stage} />
        )}

        <CallCaptions
          lines={call.captions}
          isLive={isOnCall}
          isFitted={isOnCall}
        />

        {/* The way to do the interview over, under a call that took it. */}
        {call.phase === "ended" && call.ending?.kind === "team" && (
          <StartOver
            canCall={!call.isVoiceSpent}
            hasKept
            isDisabled={call.isLeaving}
            failure={call.startOverFailure}
            onOpen={call.openStartOver}
            onCallAgain={() => call.startOverByCall()}
            onTypeInstead={call.startOverByTyping}
          />
        )}

        {/* The meter sits just above the call's buttons. */}
        {(progress.meter || isOnCall) && (
          <div
            data-testid="call-controls"
            className="flex w-full shrink-0 flex-col items-center gap-3"
          >
            {progress.meter && (
              <div className="w-full max-w-md">
                <CoverageMeter covered={progress.meter} isOver={!isOnCall} />
              </div>
            )}
            {isOnCall && <CallButtons call={call} />}
          </div>
        )}

        {(call.phase === "wrapping_up" ||
          call.phase === "saving" ||
          call.phase === "finishing") &&
          call.isPastWindow && (
            <Button
              variant="secondary"
              size="large"
              leadingIcon={KeyboardIcon}
              onClick={() => void call.typeInstead()}
            >
              Type instead
            </Button>
          )}

        {isOnCall && (
          <div className={cn("shrink-0", !panel && "mb-auto")}>
            <PrivacyNote />
          </div>
        )}
      </div>
      {panel && (
        // Beside the call, out of the row's flow, so the call never moves
        // when the panel's content changes; above it on a narrow screen. It
        // may run past the window, and the page scrolls to the rest of it.
        <div className="relative w-full lg:w-[336px] lg:shrink-0">
          <div
            data-testid="call-side-panel"
            className="flex flex-col lg:absolute lg:inset-x-0 lg:top-0 lg:pb-8"
          >
            <SidePanel
              state={panel}
              details={call.details}
              confirmed={
                isReturnedEnding(call.ending, call.isFreshEnding)
                  ? call.confirmedProfile
                  : null
              }
              readAt={call.detailsReadAt}
              isLeaving={call.isLeaving}
              onConfirm={(edits, isConfirmed) =>
                void call.meetTeam(edits, { isConfirmed })
              }
              footer={
                <PanelFailure
                  failure={call.finishFailure}
                  isLeaving={call.isLeaving}
                  onLeaveWithoutChanges={leaveWithoutChanges}
                />
              }
            />
          </div>
        </div>
      )}
    </div>
  );
}
