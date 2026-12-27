// `autogpt-app://prompt?expert=<id>&text=<message>&dictate=1`, from a link,
// Siri or Shortcuts. It only ever fills the composer; nothing is sent.
export const MAX_PROMPT_LENGTH = 1000;

export interface PromptLink {
  /** null is Otto. */
  expertID: string | null;
  text: string;
  dictate: boolean;
}

// Any scheme (a development build has its own), then `prompt`, then the query.
const PROMPT_URL = /^(?:[a-z][a-z0-9+.-]*:\/\/)?\/*prompt\/?(?:\?([^#]*))?(?:#.*)?$/i;
const OTTO = "otto";

function decode(part: string) {
  try {
    return decodeURIComponent(part.replace(/\+/g, " "));
  } catch {
    return null;
  }
}

function readQuery(query: string) {
  const params = new Map<string, string>();
  for (const pair of query.split("&")) {
    const split = pair.indexOf("=");
    const key = decode(split === -1 ? pair : pair.slice(0, split));
    const value = decode(split === -1 ? "" : pair.slice(split + 1));
    // The first of a repeated key wins, as with URLSearchParams.get.
    if (key && value !== null && !params.has(key)) params.set(key, value);
  }
  return params;
}

/** Cut by characters, so an emoji is never split in half. */
export function capPromptText(text: string) {
  if (text.trim().length === 0) return "";
  return Array.from(text).slice(0, MAX_PROMPT_LENGTH).join("");
}

/** The prompt a link asks for, or null when the link is not a prompt link. */
export function parsePromptLink(url: string): (PromptLink & { dictationToken?: string }) | null {
  const match = PROMPT_URL.exec(url.trim());
  if (!match) return null;
  const params = readQuery(match[1] ?? "");
  const expert = params.get("expert")?.trim();
  const dictate = params.get("dictate")?.toLowerCase();
  const dictationToken = params.get("dictationToken");
  return {
    expertID: expert && expert.toLowerCase() !== OTTO ? expert : null,
    text: capPromptText(params.get("text") ?? ""),
    dictate: dictate === "1" || dictate === "true",
    ...(dictationToken ? { dictationToken } : {}),
  };
}
