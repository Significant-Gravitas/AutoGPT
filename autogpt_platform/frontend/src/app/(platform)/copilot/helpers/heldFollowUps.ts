const KEY_PREFIX = "copilot-held-follow-ups:";

// What the browser wouldn't keep, its storage being off or full, beside what it
// kept before. It lasts as long as the page does.
const unsaved = new Map<string, string[]>();

function readSaved(key: string): string[] {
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

function save(key: string, texts: string[]) {
  try {
    if (texts.length === 0) window.sessionStorage.removeItem(key);
    else window.sessionStorage.setItem(key, JSON.stringify(texts));
    return true;
  } catch {
    return false;
  }
}

function without(texts: string[], text: string) {
  const index = texts.indexOf(text);
  return index === -1 ? null : texts.filter((_, i) => i !== index);
}

/**
 * A follow-up the page is holding until its own stream has settled (see
 * `useCopilotPage.onSend`) exists nowhere but in memory. These keep a copy in
 * sessionStorage for the chat it belongs to, so a reload or a switch to
 * another chat before it went out can hand it back to the composer.
 */
export function rememberHeldFollowUp(sessionId: string, text: string) {
  const key = `${KEY_PREFIX}${sessionId}`;
  const texts = [...(unsaved.get(key) ?? []), text];
  if (save(key, [...readSaved(key), ...texts])) unsaved.delete(key);
  else unsaved.set(key, texts);
}

export function forgetHeldFollowUp(sessionId: string, text: string) {
  const key = `${KEY_PREFIX}${sessionId}`;
  const others = without(unsaved.get(key) ?? [], text);
  if (others) {
    unsaved.set(key, others);
    return;
  }
  const otherSaved = without(readSaved(key), text);
  if (!otherSaved || save(key, otherSaved)) return;
  // A full storage still drops the older list, which would bring `text` back
  // after a reload.
  if (save(key, []))
    unsaved.set(key, [...otherSaved, ...(unsaved.get(key) ?? [])]);
}

/** Returns and clears what was left behind for this chat. */
export function takeHeldFollowUps(sessionId: string): string[] {
  const key = `${KEY_PREFIX}${sessionId}`;
  const texts = [...readSaved(key), ...(unsaved.get(key) ?? [])];
  unsaved.delete(key);
  save(key, []);
  return texts;
}
