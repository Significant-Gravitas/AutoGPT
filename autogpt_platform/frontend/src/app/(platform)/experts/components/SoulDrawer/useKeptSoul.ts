import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { useState } from "react";
import { isSameSoul } from "./helpers";

/** What was typed into an expert's Soul and isn't saved. The page has it, since
 *  the panel is made anew each time it opens. */
export function useKeptSoul() {
  const [kept, setKept] = useState<ExpertSoulUpdate | null>(null);
  return {
    kept,
    keep: (soul: ExpertSoulUpdate) => setKept(soul),
    drop: () => setKept(null),
    /** Drops it unless something else was typed since. */
    dropSaved: (saved: ExpertSoulUpdate) =>
      setKept((current) =>
        current && isSameSoul(current, saved) ? null : current,
      ),
  };
}

export type KeptSoul = ReturnType<typeof useKeptSoul>;
