// What the supervisor's ask doubts: going beyond the request, or a risk.
export type Doubt = "scope" | "risk";

const SAFE = "Not sure this is safe";
const GO_AHEAD = "Want me to go ahead?";
const CHECK_FIRST = "I want to check this with you before I go ahead.";

export function toDoubt(value: unknown): Doubt | null {
  return value === "scope" || value === "risk" ? value : null;
}

// As the backend words it for Home and the channels (gate/supervisor_words.py):
// a doubt about scope is the Expert's own question; a risk keeps "safe". The
// LLM alone names no doubt and writes its reason for engineers, so the card
// asks in a plain sentence of its own.
export function supervisorLine(
  reason: string,
  doubt: Doubt | null,
  decidedBy: string | null = null,
) {
  if (doubt === "scope") {
    const sentence = asSentence(reason);
    return sentence.endsWith("?") ? sentence : `${sentence} ${GO_AHEAD}`;
  }
  if (doubt === "risk") return `${SAFE}. ${asSentence(reason)}`;
  if (decidedBy === "llm") return CHECK_FIRST;
  return `${SAFE}: ${reason}`;
}

function asSentence(text: string) {
  const capital = text.charAt(0).toUpperCase() + text.slice(1);
  return /[.!?]$/.test(capital) ? capital : `${capital}.`;
}
