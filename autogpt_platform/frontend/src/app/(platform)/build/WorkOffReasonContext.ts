import { createContext } from "react";

// Why new work is off in the open workflow's organization, or null. The canvas
// reads the plan once for all of its blocks.
export const WorkOffReasonContext = createContext<string | null>(null);
