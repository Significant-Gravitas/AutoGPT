"use client";

import { parseAsBoolean, useQueryState } from "nuqs";
import { useEffect } from "react";

/** Takes `run` out of the address where there is nothing to run, so that a
 *  later visit doesn't open the run dialog by itself. */
export function useDropRunLink(hasNothingToRun: boolean) {
  const [run, setRun] = useQueryState("run", parseAsBoolean);

  useEffect(() => {
    if (run !== null && hasNothingToRun) void setRun(null);
  }, [run, hasNothingToRun, setRun]);
}
