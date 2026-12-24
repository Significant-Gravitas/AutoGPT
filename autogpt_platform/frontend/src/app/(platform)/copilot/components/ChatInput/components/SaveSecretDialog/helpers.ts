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
 *  where the caret belongs: just after the first one. Where it is only part of
 *  a longer key, that is another key, and stays. */
export function replaceSecret(
  text: string,
  secret: string,
  replacement: string,
): { value: string; caret: number } | null {
  const others = findSaveableSecrets(text).filter(
    (found) => found.secret.value !== secret,
  );
  let value = "";
  let end = 0;
  let caret: number | null = null;
  let start = text.indexOf(secret);
  while (start >= 0) {
    const after = start + secret.length;
    const isPartOfAnother = others.some(
      ({ index, secret: other }) =>
        index <= start && after <= index + other.value.length,
    );
    if (!isPartOfAnother) {
      value += text.slice(end, start) + replacement;
      caret ??= value.length;
      end = after;
    }
    start = text.indexOf(secret, after);
  }
  return caret === null ? null : { value: value + text.slice(end), caret };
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
