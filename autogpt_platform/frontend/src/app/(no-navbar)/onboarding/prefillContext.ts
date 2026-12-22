import { createContext, useContext } from "react";
import type { OnboardingPrefill } from "./prefill";

export const OnboardingPrefillContext = createContext<OnboardingPrefill | null>(
  null,
);

/** What the server read for the first render, or null when it read nothing. */
export function useOnboardingPrefill() {
  return useContext(OnboardingPrefillContext);
}
