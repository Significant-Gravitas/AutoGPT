"use client";

import { useHireTargetStore } from "@/services/experts/hire-target";
import { useEffect } from "react";

/** Forgets who the last hire was for, once the person leaves the Marketplace:
 *  it stands in the layout of all its pages. */
export function ForgetHireTarget() {
  const forget = useHireTargetStore((state) => state.forget);

  useEffect(
    () => () => {
      // React's development mode unmounts it once at the start, too.
      if (!window.location.pathname.startsWith("/marketplace")) forget();
    },
    [forget],
  );

  return null;
}
