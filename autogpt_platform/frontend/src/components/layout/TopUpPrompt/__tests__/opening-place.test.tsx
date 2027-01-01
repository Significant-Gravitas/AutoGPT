import { TopUpPromptProvider } from "@/components/layout/TopUpPrompt/TopUpPromptProvider";
import { useOrgTeamStore } from "@/services/org-team/store";
import { act, render, screen } from "@/tests/integrations/test-utils";
import { afterEach, expect, it, vi } from "vitest";

// Their own credits are used up, and everything about that is already known.
vi.mock("@/hooks/useCredits", () => ({
  default: () => ({
    credits: 0,
    autoTopUpConfig: { amount: 0, threshold: 0 },
  }),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { id: "sam" }, isLoggedIn: true }),
}));
vi.mock("@/providers/onboarding/onboarding-provider", async (importActual) => ({
  ...(await importActual<
    typeof import("@/providers/onboarding/onboarding-provider")
  >()),
  useOnboarding: () => ({ isOnboardingComplete: true }),
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: true, isResolved: true }),
}));

const PROMPT = /keep your workflows and experts/i;

afterEach(() => {
  vi.unstubAllEnvs();
  window.localStorage.clear();
});

it("asks nobody to top up before it is known that the credits are theirs to use", async () => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  useOrgTeamStore.setState({ isLoaded: false });
  render(<TopUpPromptProvider>Any page</TopUpPromptProvider>);
  expect(screen.getByText("Any page")).toBeDefined();
  expect(screen.queryByText(PROMPT)).toBeNull();

  act(() => useOrgTeamStore.setState({ isLoaded: true }));

  expect(await screen.findByText(PROMPT)).toBeDefined();
});
