import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { getV1CheckIfOnboardingIsCompleted } from "@/app/api/__generated__/endpoints/onboarding/onboarding";
import { getGetV1CheckIfOnboardingIsCompletedMockHandler200 } from "@/app/api/__generated__/endpoints/onboarding/onboarding.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { OTHER_ACCOUNT_PATH } from "@/lib/auth/link-account";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import OtherAccountPage from "../page";

// The page as the app renders it: inside the real onboarding provider, which
// sends an account with onboarding still to do from most pages to the wizard.

const router = vi.hoisted(() => ({
  back: vi.fn(),
  forward: vi.fn(),
  prefetch: vi.fn(),
  push: vi.fn(),
  refresh: vi.fn(),
  replace: vi.fn(),
}));
const address = vi.hoisted(() => ({ pathname: "" }));

vi.mock("next/navigation", () => ({
  usePathname: () => address.pathname,
  useRouter: () => router,
  useSearchParams: () => new URLSearchParams(),
}));

function serveUnfinishedOnboarding() {
  const asked = { times: 0 };
  server.use(
    getGetV1CheckIfOnboardingIsCompletedMockHandler200(() => {
      asked.times += 1;
      return { is_completed: false };
    }),
  );
  return asked;
}

beforeEach(() => {
  vi.clearAllMocks();
  address.pathname = OTHER_ACCOUNT_PATH;
  useAuthStore.setState({
    user: { id: "new-account", email: "new@example.com" } as never,
    hasLoadedUser: true,
    isUserLoading: false,
  });
});

afterEach(() => {
  cleanup();
  useAuthStore.getState().cleanup();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

test("an account with onboarding still to do reads the page before the wizard", async () => {
  const onboarding = serveUnfinishedOnboarding();

  render(<OtherAccountPage />);

  expect(
    await screen.findByText(/signed in as new@example\.com/),
  ).toBeDefined();
  expect(screen.getByRole("button", { name: "Sign out" })).toBeDefined();
  // The provider asks at the mount, so its question would be in before this one.
  await getV1CheckIfOnboardingIsCompleted();
  expect(onboarding.times).toBe(1);
  expect(router.replace).not.toHaveBeenCalled();
});

test("going on to the app from the page leads to the wizard", async () => {
  serveUnfinishedOnboarding();
  const { rerender } = render(<OtherAccountPage />);
  await screen.findByText(/signed in as new@example\.com/);

  address.pathname = "/home";
  rerender(<div>Home</div>);

  await waitFor(() =>
    expect(router.replace).toHaveBeenCalledWith("/onboarding"),
  );
});
