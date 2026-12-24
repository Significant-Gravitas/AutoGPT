import { isTouchDevice } from "@/lib/platform";
import {
  useInsertionEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type FormEvent,
} from "react";
import { getInputPlaceholder } from "../EmptySession/helpers";
import {
  dropPendingSend,
  markSendPending,
  readFrame,
  type FrameSnapshot,
} from "./chatFrameHandoff";
import { readBannerVisible } from "../NotificationBanner/helpers";
import {
  FRAME_BANNER_ROOM_ATTRIBUTE,
  FRAME_COMPOSING_ATTRIBUTE,
  FRAME_HYDRATED_ATTRIBUTE,
} from "./frameScript";

// How long a press outlives a pointerup that brings no click.
const PRESS_RELEASE_GRACE_MS = 500;

export function useChatFrame(
  hasSession: boolean,
  onUnmount?: (snapshot: FrameSnapshot | null) => void,
  onBusyChange?: (isBusy: boolean) => void,
  restore?: () => FrameSnapshot | null,
) {
  const ref = useRef<HTMLDivElement>(null);
  // A conversation left and come back to before the chat loads shows what was
  // typed for it, or its handover would hand on an empty box instead.
  const [restored] = useState(() => restore?.() ?? null);
  const onUnmountRef = useRef(onUnmount);
  const onBusyChangeRef = useRef(onBusyChange);
  useInsertionEffect(() => {
    onUnmountRef.current = onUnmount;
    onBusyChangeRef.current = onBusyChange;
  });
  const isHydrating = useSyncExternalStore(
    subscribeToNothing,
    () => false,
    () => true,
  );

  // The cleanup records the box for the chat: it runs before React removes
  // the node, so the box is still there and still focused.
  useLayoutEffect(() => {
    const root = ref.current;
    if (!root) return;
    root.setAttribute(FRAME_HYDRATED_ATTRIBUTE, "");
    root.toggleAttribute(FRAME_BANNER_ROOM_ATTRIBUTE, readBannerVisible());
    const input = root.querySelector("textarea");
    if (input && !hasSession)
      input.placeholder = getInputPlaceholder(window.innerWidth);
    if (input && restored)
      input.setSelectionRange(
        restored.selectionStart,
        restored.selectionEnd,
        restored.selectionDirection,
      );
    if (input && !isTouchDevice() && document.activeElement === document.body)
      input.focus({ preventScroll: true });
    const stopWatching =
      input &&
      watchFrameBusy(root, input, (isBusy) =>
        onBusyChangeRef.current?.(isBusy),
      );
    function dropSendOfEmptiedBox() {
      if (root && !input?.value.trim()) dropPendingSend(root);
    }
    input?.addEventListener("input", dropSendOfEmptiedBox);
    return () => {
      onUnmountRef.current?.(readFrame(root));
      stopWatching?.();
      input?.removeEventListener("input", dropSendOfEmptiedBox);
    };
  }, [hasSession, restored]);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = new FormData(event.currentTarget).get("message");
    if (ref.current && typeof text === "string" && text.trim())
      markSendPending(ref.current);
  }

  return {
    ref,
    isHydrating,
    composer: {
      stacked: !hasSession,
      placeholder: hasSession
        ? "What else can I help with?"
        : getInputPlaceholder(),
      defaultValue: restored?.value,
      onSubmit: handleSubmit,
    },
  };
}

/** Reports whether an IME composition or a press is under way in the frame,
 *  either of which a new box would cut off. */
function watchFrameBusy(
  root: HTMLElement,
  input: HTMLTextAreaElement,
  onChange: (isBusy: boolean) => void,
) {
  let isComposing = root.hasAttribute(FRAME_COMPOSING_ATTRIBUTE);
  let isPressed = false;
  let pressEnd: ReturnType<typeof setTimeout> | undefined;

  function compose(event: Event) {
    isComposing = event.type === "compositionstart";
    onChange(isComposing || isPressed);
  }

  function press() {
    clearTimeout(pressEnd);
    isPressed = true;
    onChange(true);
  }

  // A press ends after its click has run, so a send ends up pending in the
  // frame; one that never clicks ends soon after its pointerup.
  function release(event: Event) {
    if (!isPressed) return;
    clearTimeout(pressEnd);
    pressEnd = setTimeout(
      () => {
        isPressed = false;
        onChange(isComposing);
      },
      event.type === "pointerup" ? PRESS_RELEASE_GRACE_MS : 0,
    );
  }

  input.addEventListener("compositionstart", compose);
  input.addEventListener("compositionend", compose);
  root.addEventListener("pointerdown", press);
  for (const type of ["pointerup", "pointercancel", "click"])
    window.addEventListener(type, release, true);
  onChange(isComposing);
  return () => {
    clearTimeout(pressEnd);
    input.removeEventListener("compositionstart", compose);
    input.removeEventListener("compositionend", compose);
    root.removeEventListener("pointerdown", press);
    for (const type of ["pointerup", "pointercancel", "click"])
      window.removeEventListener(type, release, true);
  };
}

function subscribeToNothing() {
  return () => {};
}
