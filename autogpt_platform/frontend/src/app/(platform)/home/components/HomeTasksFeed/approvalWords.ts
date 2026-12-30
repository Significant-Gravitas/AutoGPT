import type { ApprovalItem } from "@/app/(platform)/copilot/components/ApprovalQueue/helpers";

/** The words a group of approvals is answered in: "Send all 10",
 *  "8 emails sent". Read from the call the Expert parked, never guessed
 *  from free text: an action the table does not know is approved. */
export interface ApprovalWords {
  verb: string;
  pastVerb: string;
  noun: { one: string; many: string };
}

const PAST: Record<string, string> = {
  send: "sent",
  post: "posted",
  publish: "published",
  reply: "sent",
  refund: "refunded",
  delete: "deleted",
  create: "created",
  edit: "edited",
  update: "updated",
  schedule: "scheduled",
  move: "moved",
  share: "shared",
  invite: "invited",
  upload: "uploaded",
  book: "booked",
  cancel: "cancelled",
  run: "run",
  start: "started",
  pause: "paused",
  resume: "resumed",
};

// A verb's usual thing when the call names none: what a "Send" sends.
const THING: Record<string, string> = {
  send: "message",
  post: "post",
  publish: "post",
  reply: "reply",
  refund: "refund",
  run: "step",
  // "Start “Find the right person”": a part of the task.
  start: "part",
};

const MAIL = /mail|outlook/i;
const STOP = new Set(["a", "an", "the", "this", "these", "your", "my"]);
const LINKS = new Set(["in", "on", "into", "to", "from", "for", "with", "of"]);

const APPROVE: ApprovalWords = {
  verb: "Approve",
  pastVerb: "approved",
  noun: { one: "step", many: "steps" },
};

export function approvalWords(item: ApprovalItem | null): ApprovalWords {
  if (!item) return APPROVE;
  // A block names its action in its own name ("Gmail Send"); a tool in the
  // headline ("Post a message").
  const sources =
    item.subject.kind === "block"
      ? [item.subject.name, item.headline.ask]
      : [item.headline.ask];
  for (const source of sources) {
    const words = source.split(/\s+/).filter(Boolean);
    const at = words.findIndex((word) => word.toLowerCase() in PAST);
    if (at < 0) continue;
    const verb = words[at].toLowerCase();
    const one =
      verb === "send" && MAIL.test(item.subject.name)
        ? "email"
        : (thingAfter(words.slice(at + 1)) ?? THING[verb] ?? "step");
    return {
      verb: verb.charAt(0).toUpperCase() + verb.slice(1),
      pastVerb: PAST[verb],
      noun: { one, many: pluralOf(one) },
    };
  }
  return APPROVE;
}

/** "a posted message in the channel" -> "message". */
function thingAfter(words: string[]) {
  const end = words.findIndex((word) => LINKS.has(word.toLowerCase()));
  const phrase = (end < 0 ? words : words.slice(0, end)).filter(
    (word) => !STOP.has(word.toLowerCase()),
  );
  const last = phrase.at(-1)?.toLowerCase();
  if (!last || !/^[a-z-]+$/.test(last)) return null;
  return singularOf(last);
}

export function pluralOf(word: string) {
  if (/[^aeiou]y$/.test(word)) return `${word.slice(0, -1)}ies`;
  if (/(s|x|ch|sh)$/.test(word)) return `${word}es`;
  return `${word}s`;
}

function singularOf(word: string) {
  if (/ies$/.test(word)) return `${word.slice(0, -3)}y`;
  if (/(ss|us)$/.test(word)) return word;
  if (/(x|ch|sh|ss)es$/.test(word)) return word.slice(0, -2);
  if (/s$/.test(word)) return word.slice(0, -1);
  return word;
}
