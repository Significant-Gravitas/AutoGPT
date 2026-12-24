import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import {
  useEffect,
  useInsertionEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import type { FrameSnapshot } from "./chatFrameHandoff";

// Past this the chat is shown however its load went, so a load that never
// settles can't hold the frame for good.
export const FRAME_FALLBACK_MS = 15_000;
// A chat waiting for its first greeting keeps the frame past the fallback,
// and so does a composition or a press in it, but no longer than this, so
// neither a request that never answers nor a composition that never ends can
// keep it. What is in the box goes to the chat either way.
export const FRAME_WAITING_LIMIT_MS = 120_000;

/** Whether the server-rendered frame is still the message box: only a page
 *  from the server's HTML has it, until the chat under it can take the box. */
export function useChatFrameHandoff(
  isChatMounted: boolean,
  sessionId: string | null,
) {
  const isHydrating = useSyncExternalStore(
    subscribeToNothing,
    () => false,
    () => true,
  );
  const [startedWithFrame] = useState(isHydrating);
  const [chatLoad, setChatLoad] = useState({
    isLoaded: false,
    flagReady: false,
  });
  const [hasTimedOut, setHasTimedOut] = useState(false);
  const [isPastWaitingLimit, setIsPastWaitingLimit] = useState(false);
  const [isChatWaiting, setIsChatWaiting] = useState(false);
  const [isFrameBusy, setIsFrameBusy] = useState(false);
  const [isHandedOver, setIsHandedOver] = useState(false);
  // Each conversation's box, for that conversation's composer only.
  const snapshots = useRef(new Map<string, FrameSnapshot>());
  const currentSession = useRef(sessionId);
  useInsertionEffect(() => {
    const left = currentSession.current ?? "";
    currentSession.current = sessionId;
    // A send waits only for its own chat's load; leaving that chat drops it.
    const kept = snapshots.current.get(left);
    if (left !== (sessionId ?? "") && kept?.sendPending) {
      snapshots.current.set(left, { ...kept, sendPending: false });
    }
  });
  // The chat swaps its whole subtree when this flag answers, so the frame
  // waits for it rather than hand its box to a composer about to be replaced.
  const streamRuntime = useFlagStatus(Flag.COPILOT_STREAM_RUNTIME);
  // Only a report made after the flag answered comes from the chat body that
  // stays; reporters report again when it does.
  const isChatLoaded = chatLoad.isLoaded && chatLoad.flagReady;
  const canTakeBox = isChatLoaded || (hasTimedOut && !isChatWaiting);
  const isReady =
    isChatMounted &&
    streamRuntime.ready &&
    (isPastWaitingLimit || (canTakeBox && !isFrameBusy));
  // Once handed over the box stays with the chat, even if the chat reloads.
  if (startedWithFrame && isReady && !isHandedOver) setIsHandedOver(true);
  const isShown = startedWithFrame && !isHandedOver && !isReady;

  useEffect(() => {
    if (!isShown || !isChatMounted) return;
    const fallback = setTimeout(() => setHasTimedOut(true), FRAME_FALLBACK_MS);
    const limit = setTimeout(
      () => setIsPastWaitingLimit(true),
      FRAME_WAITING_LIMIT_MS,
    );
    return () => {
      clearTimeout(fallback);
      clearTimeout(limit);
    };
  }, [isShown, isChatMounted]);

  function keepSnapshot(next: FrameSnapshot | null, forSession: string | null) {
    if (next) snapshots.current.set(forSession ?? "", next);
    else snapshots.current.delete(forSession ?? "");
  }

  function keptSnapshot(forSession: string | null) {
    return snapshots.current.get(forSession ?? "") ?? null;
  }

  function takeSnapshot() {
    const key = currentSession.current ?? "";
    const taken = snapshots.current.get(key) ?? null;
    snapshots.current.delete(key);
    return taken;
  }

  function reportChatLoaded(isLoaded: boolean) {
    const flagReady = streamRuntime.ready;
    setChatLoad((last) =>
      last.isLoaded === isLoaded && last.flagReady === flagReady
        ? last
        : { isLoaded, flagReady },
    );
  }

  function reportChatWaiting(isWaiting: boolean) {
    setIsChatWaiting(isWaiting);
  }

  function reportFrameBusy(isBusy: boolean) {
    setIsFrameBusy(isBusy);
  }

  return {
    isShown,
    keepSnapshot,
    keptSnapshot,
    takeSnapshot,
    reportChatLoaded,
    reportChatWaiting,
    reportFrameBusy,
  };
}

function subscribeToNothing() {
  return () => {};
}
