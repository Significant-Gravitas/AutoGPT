import {
  findSaveableSecrets,
  type SaveableSecret,
} from "@/lib/secret-detection";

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

/** Puts `replacement` wherever the key `secret` appears in `text`, and says
 *  where the caret belongs: just after the first one. A longer key that only
 *  starts with `secret` is another key, and stays. */
export function replaceSecret(
  text: string,
  secret: string,
  replacement: string,
): { value: string; caret: number } | null {
  const starts = findSaveableSecrets(text)
    .filter((found) => found.secret.value === secret)
    .map((found) => found.index);
  if (starts.length === 0) return null;
  let value = "";
  let end = 0;
  for (const start of starts) {
    value += text.slice(end, start) + replacement;
    end = start + secret.length;
  }
  return {
    value: value + text.slice(end),
    caret: starts[0] + replacement.length,
  };
}

/** Where the connection goes: always the account, and in an expert's chat
 *  also shared with that expert, who is the one named as using it. */
export function whereSavedText({
  noun,
  assistantName,
  sharedWith,
}: {
  noun: SaveableSecret["noun"];
  assistantName: string;
  sharedWith: string | null;
}) {
  const shared = sharedWith ? `, and shared with ${sharedWith}` : "";
  return `It's saved to your account, under Integrations, where you can see or delete it${shared}. In your message, the ${noun} is replaced with the connection's name, which ${assistantName} can use.`;
}
