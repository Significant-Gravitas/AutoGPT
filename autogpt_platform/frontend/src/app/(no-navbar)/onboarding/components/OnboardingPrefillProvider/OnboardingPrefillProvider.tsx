"use client";

import { HydrationBoundary } from "@tanstack/react-query";
import { type ReactNode, use, useState } from "react";
import type { OnboardingPrefill } from "../../prefill";
import { OnboardingPrefillContext } from "../../prefillContext";
import { prefilledQueries } from "./helpers";

interface Props {
  // Started by the layout on the server; it never rejects.
  prefill: Promise<OnboardingPrefill>;
  children: ReactNode;
}

// Hands the wizard what the server read before its first render, so the page
// renders its step as soon as it hydrates instead of asking for each read
// from the browser first.
export function OnboardingPrefillProvider({ prefill, children }: Props) {
  const data = use(prefill);
  // Once per mount: a later render of the layout must not replace newer data.
  const [queries] = useState(() => prefilledQueries(data));
  const [value] = useState(data);
  return (
    <HydrationBoundary state={queries}>
      <OnboardingPrefillContext.Provider value={value}>
        {children}
      </OnboardingPrefillContext.Provider>
    </HydrationBoundary>
  );
}
