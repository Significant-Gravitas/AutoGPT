import {
  useEffect,
  useInsertionEffect,
  useRef,
  useState,
  type SetStateAction,
} from "react";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useReadEveryRender } from "@/hooks/useReadEveryRender";
import { useCopilotUIStore } from "../../store";

const subscribers = new Map<string, Set<(value: string) => void>>();
// Drafts browser storage refused, for a reader that doesn't follow the draft.
// A draft leaves once storage takes a later write of it.
const written = new Map<string, string>();

function readDraft(key: string | null) {
  if (!key || typeof window === "undefined") return "";
  try {
    return sessionStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
}

function writeDraft(key: string | null, value: string) {
  if (!key || typeof window === "undefined") return;
  try {
    if (value) sessionStorage.setItem(key, value);
    else sessionStorage.removeItem(key);
    written.delete(key);
  } catch {
    /* Keep the in-memory draft when browser storage is unavailable. */
    written.set(key, value);
  }
  subscribers.get(key)?.forEach((receive) => receive(value));
}

/** Where the browser keeps a draft, or null when it is kept nowhere. */
export function useDraftKey(draftKey?: string) {
  const userID = useAuthStore((state) => state.user?.id);
  return draftKey && userID
    ? `autogpt:chat-draft:${encodeURIComponent(userID)}:${encodeURIComponent(draftKey)}`
    : null;
}

export function useChatDraft(draftKey?: string) {
  const key = useDraftKey(draftKey);
  const [snapshot, setSnapshot] = useState(() => ({
    key,
    value: readDraft(key),
  }));
  const unsynced = useReadEveryRender(() =>
    snapshot.key === key ? null : readDraft(key),
  );
  const visible = unsynced === null ? snapshot : { key, value: unsynced };
  const current = useRef(visible);
  useInsertionEffect(() => {
    current.current = visible;
  });
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    if (!key) return;
    function receive(value: string) {
      const next = { key, value };
      current.current = next;
      setSnapshot(next);
    }
    const listeners = subscribers.get(key) ?? new Set();
    listeners.add(receive);
    subscribers.set(key, listeners);
    return () => {
      listeners.delete(receive);
      if (!listeners.size) subscribers.delete(key);
    };
  }, [key]);
  function setValue(update: SetStateAction<string>) {
    const previous =
      mounted.current && current.current.key === key
        ? current.current.value
        : readDraft(key);
    const value = typeof update === "function" ? update(previous) : update;
    if (value === previous) return;
    writeDraft(key, value);
    if (mounted.current && current.current.key === key) {
      const next = { key, value };
      current.current = next;
      setSnapshot(next);
    }
  }
  return [visible.value, setValue] as const;
}

/** The draft for a hook that acts on it without showing it. It is read when
 *  asked rather than followed, so typing doesn't re-render the hook's host. */
export function useChatDraftAccess(draftKey?: string) {
  const key = useDraftKey(draftKey);
  function read() {
    return (key && written.get(key)) ?? readDraft(key);
  }
  function write(update: SetStateAction<string>) {
    writeDraft(key, typeof update === "function" ? update(read()) : update);
  }
  /** Puts back text that didn't go out. A composer that shows this draft does
   *  it itself, without getting in the way of somebody typing. */
  function giveBack(text: string) {
    if (key && subscribers.has(key))
      useCopilotUIStore.getState().restoreDraft(text);
    else write((current) => restoreFailedDraft(current, text));
  }
  return { read, write, giveBack };
}

/** A failed send must never cost the user their words. The composer was
 *  cleared eagerly, so the failed message goes back in — and if they started
 *  a new draft during the stream, BOTH are kept: silently picking a winner
 *  deletes the other one for good. */
export function restoreFailedDraft(current: string, failed: string) {
  if (!current.trim() || current === failed) return failed;
  return `${failed}\n\n${current}`;
}
