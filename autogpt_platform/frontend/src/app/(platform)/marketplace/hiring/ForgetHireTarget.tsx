"use client";

import { useHireTargetStore } from "@/services/experts/hire-target";
import { useEffect } from "react";

/** Forgets who the last hire was for, once the person leaves the Marketplace. */
export function ForgetHireTarget() {
  const forget = useHireTargetStore((state) => state.forget);

  useEffect(
    () => () => {
      // Going from the list to an expert unmounts this too, and is no leaving.
      if (!window.location.pathname.startsWith("/marketplace")) forget();
    },
    [forget],
  );

  return null;
}
