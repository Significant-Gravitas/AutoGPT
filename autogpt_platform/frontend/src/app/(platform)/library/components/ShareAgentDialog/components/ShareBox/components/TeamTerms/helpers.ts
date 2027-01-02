import { teamInSentence } from "@/app/(platform)/teams/helpers";

import type { TeamNames } from "./TeamTerms";

/** A long name leaves the sentences about putting a team back. */
export function namesInPutBack({ atStart, inside }: TeamNames): TeamNames {
  return {
    atStart: teamInSentence(atStart, "This team"),
    inside: teamInSentence(inside),
  };
}
