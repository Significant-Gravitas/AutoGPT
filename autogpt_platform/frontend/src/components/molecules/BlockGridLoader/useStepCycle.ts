import { useEffect, useState } from "react";

/** Walks through the steps one at a time and rests on the last, so the status
 *  never circles back to a step it has already shown. */
export function useStepCycle(steps: string[], intervalMs: number) {
  const [index, setIndex] = useState(0);
  const lastIndex = steps.length - 1;

  useEffect(() => {
    if (index >= lastIndex) return;
    const timer = window.setTimeout(() => setIndex(index + 1), intervalMs);
    return () => window.clearTimeout(timer);
  }, [index, lastIndex, intervalMs]);

  return steps[Math.min(index, lastIndex)] ?? null;
}
