import type { SaveableSecret } from "@/lib/secret-detection";

/** "OpenAI key (from chat, 10 Dec)": says where the connection came from, so
 *  it can be told apart from one added under Integrations. */
export function defaultConnectionName(secret: SaveableSecret, now: Date) {
  const day = now.toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
  });
  return `${secret.service} ${secret.noun} (from chat, ${day})`;
}

/** Enough of the key to recognise it, never enough to use it. */
export function maskSecret(value: string) {
  return `${value.slice(0, 8)}…${value.slice(-4)}`;
}

/** Puts `replacement` wherever `secret` appears in `text`, and says where the
 *  caret belongs: just after the first one. */
export function replaceSecret(
  text: string,
  secret: string,
  replacement: string,
): { value: string; caret: number } | null {
  const first = text.indexOf(secret);
  if (first < 0) return null;
  return {
    value: text.split(secret).join(replacement),
    caret: first + replacement.length,
  };
}
