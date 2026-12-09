// What the supervisor's ask doubts: going beyond the request, or a risk.
export type Doubt = "scope" | "risk";

const SAFE = "Not sure this is safe";
const GO_AHEAD = "Want me to go ahead?";

export function toDoubt(value: unknown): Doubt | null {
  return value === "scope" || value === "risk" ? value : null;
}

// As the backend words it for Home and the channels (gate/supervisor_words.py):
// a doubt about scope is the Expert's own question; a risk keeps "safe".
export function supervisorLine(reason: string, doubt: Doubt | null) {
  if (doubt === "scope") {
    const sentence = asSentence(reason);
    return sentence.endsWith("?") ? sentence : `${sentence} ${GO_AHEAD}`;
  }
  if (doubt === "risk") return `${SAFE}. ${asSentence(reason)}`;
  return `${SAFE}: ${reason}`;
}

function asSentence(text: string) {
  const capital = text.charAt(0).toUpperCase() + text.slice(1);
  return /[.!?]$/.test(capital) ? capital : `${capital}.`;
}
