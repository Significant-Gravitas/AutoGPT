const KEY_PREFIX = "copilot-held-follow-ups:";

// What the browser wouldn't keep, its storage being off or full. It lasts as
// long as the page does.
const unsaved = new Map<string, string[]>();

function read(key: string): string[] {
  const kept = unsaved.get(key);
  if (kept) return kept;
  try {
    const parsed: unknown = JSON.parse(
      window.sessionStorage.getItem(key) ?? "[]",
    );
    return Array.isArray(parsed)
      ? parsed.filter((entry): entry is string => typeof entry === "string")
      : [];
  } catch {
    return [];
  }
}

function write(key: string, texts: string[]) {
  unsaved.delete(key);
  try {
    if (texts.length === 0) window.sessionStorage.removeItem(key);
    else window.sessionStorage.setItem(key, JSON.stringify(texts));
  } catch {
    if (texts.length > 0) unsaved.set(key, texts);
  }
}

/**
 * A follow-up the page is holding until its own stream has settled (see
 * `useCopilotPage.onSend`) exists nowhere but in memory. These keep a copy in
 * sessionStorage for the chat it belongs to, so a reload or a switch to
 * another chat before it went out can hand it back to the composer.
 */
export function rememberHeldFollowUp(sessionId: string, text: string) {
  const key = `${KEY_PREFIX}${sessionId}`;
  write(key, [...read(key), text]);
}

export function forgetHeldFollowUp(sessionId: string, text: string) {
  const key = `${KEY_PREFIX}${sessionId}`;
  const texts = read(key);
  const index = texts.indexOf(text);
  if (index === -1) return;
  write(
    key,
    texts.filter((_, i) => i !== index),
  );
}

/** Returns and clears what was left behind for this chat. */
export function takeHeldFollowUps(sessionId: string): string[] {
  const key = `${KEY_PREFIX}${sessionId}`;
  const texts = read(key);
  write(key, []);
  return texts;
}
