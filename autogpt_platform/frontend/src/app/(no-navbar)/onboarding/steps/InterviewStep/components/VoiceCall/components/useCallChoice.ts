import { useEffect, useState } from "react";
import {
  type CallStartFailure,
  callStartFailureCopy,
  callWaitCopy,
  callWaitLabel,
} from "../helpers";

const WAIT_TICK_MS = 1_000;

interface Wait {
  failure: CallStartFailure | null;
  // When the person's calls come back (epoch ms), and when that was said.
  until: number | null;
  from: number;
}

function waitOf(failure: CallStartFailure | null): Wait {
  const from = Date.now();
  const seconds = failure?.kind === "busy" ? failure.retryAfterSeconds : null;
  return { failure, until: seconds ? from + seconds * 1000 : null, from };
}

// The choice's buttons and its line under them. While the person's calls
// are spent for now, typing leads and the call button counts down to when it
// works again; once their voice time is used up, typing leads and there is no
// call button; any other failure shows as an error.
export function useCallChoice(failure: CallStartFailure | null) {
  const [wait, setWait] = useState(() => waitOf(failure));
  if (failure !== wait.failure) setWait(waitOf(failure));
  const [now, setNow] = useState(() => Date.now());

  const until = wait.until;
  useEffect(() => {
    if (until === null) return;
    const timer = setInterval(() => {
      setNow(Date.now());
      if (Date.now() >= until) clearInterval(timer);
    }, WAIT_TICK_MS);
    return () => clearInterval(timer);
  }, [until]);

  const isBusy = failure?.kind === "busy";
  const isSpent = failure?.kind === "spent";
  const secondsLeft =
    until === null ? null : (until - Math.max(now, wait.from)) / 1000;
  const isWaitOver = secondsLeft !== null && secondsLeft <= 0;
  const isWaiting = secondsLeft !== null && secondsLeft > 0;

  return {
    canCall: !isSpent,
    waitLabel: isWaiting ? callWaitLabel(secondsLeft) : null,
    prefersTyping: isSpent || (isBusy && !isWaitOver),
    waitMessage: waitMessageOf(failure, {
      isWaitOver,
      secondsLeft: isWaiting ? secondsLeft : null,
    }),
    error:
      failure && !isBusy && !isSpent ? callStartFailureCopy(failure) : null,
  };
}

function waitMessageOf(
  failure: CallStartFailure | null,
  {
    isWaitOver,
    secondsLeft,
  }: { isWaitOver: boolean; secondsLeft: number | null },
) {
  if (failure?.kind === "spent") return callStartFailureCopy(failure);
  if (failure?.kind === "busy" && !isWaitOver) return callWaitCopy(secondsLeft);
  return null;
}
