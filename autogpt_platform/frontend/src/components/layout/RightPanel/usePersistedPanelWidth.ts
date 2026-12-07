import { useEffect, useRef, useState } from "react";
import { Key, storage } from "@/services/storage/local-storage";

// Writes wait until the drag pauses: a drag reports a width every frame.
const PERSIST_DELAY_MS = 200;

interface Args {
  storageKey: Key;
  defaultWidth: number;
  minWidth: number;
  maxWidth: number;
}

interface PendingWrite {
  width: number | null;
  timer: ReturnType<typeof setTimeout> | undefined;
}

function readStoredWidth({
  storageKey,
  defaultWidth,
  minWidth,
  maxWidth,
}: Args) {
  const raw = Number(storage.get(storageKey));
  if (!Number.isFinite(raw) || raw <= 0) return defaultWidth;
  return Math.min(maxWidth, Math.max(minWidth, raw));
}

function flushWidth(storageKey: Key, pending: PendingWrite) {
  clearTimeout(pending.timer);
  if (pending.width == null) return;
  storage.set(storageKey, String(Math.round(pending.width)));
  pending.width = null;
}

// A docked panel's width, kept across visits under its own storage key.
export function usePersistedPanelWidth(args: Args) {
  const { storageKey } = args;
  const [width, setWidth] = useState(() => readStoredWidth(args));
  const pendingRef = useRef<PendingWrite>({ width: null, timer: undefined });

  // Leaving the page mid-drag still keeps the last width.
  useEffect(() => {
    const pending = pendingRef.current;
    return () => flushWidth(storageKey, pending);
  }, [storageKey]);

  function changeWidth(next: number) {
    setWidth(next);
    const pending = pendingRef.current;
    pending.width = next;
    clearTimeout(pending.timer);
    pending.timer = setTimeout(
      () => flushWidth(storageKey, pending),
      PERSIST_DELAY_MS,
    );
  }

  return { width, setWidth: changeWidth };
}
