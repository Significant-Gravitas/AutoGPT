import { createContext } from "react";

// Why the server reads nothing aloud in the open chat, or null. The chat reads
// the plan once for all of its replies.
export const VoiceOffReasonContext = createContext<string | null>(null);
