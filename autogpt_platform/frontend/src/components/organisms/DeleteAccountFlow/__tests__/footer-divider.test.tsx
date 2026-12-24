import { mockAccountDeletionAPI } from "@/tests/integrations/account-deletion-fixtures";
import { render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { DeleteAccountFlow } from "../DeleteAccountFlow";

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/settings/account",
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "jane@example.com", user_metadata: {} },
    logOut: vi.fn(),
  }),
}));

/** An observer that hands over several reports in one call, oldest first,
 *  as a busy browser does with the reports it queued. `inView` says, in
 *  order, whether the end of the dialog was on screen in each. Stub it with
 *  `vi.stubGlobal("IntersectionObserver", reportsInOneCall(...))`. */
function reportsInOneCall(...inView: boolean[]) {
  return class {
    constructor(private callback: IntersectionObserverCallback) {}
    observe(target: Element) {
      this.callback(
        inView.map((isIntersecting) => ({
          isIntersecting,
          intersectionRatio: isIntersecting ? 1 : 0,
          target,
        })) as IntersectionObserverEntry[],
        this as unknown as IntersectionObserver,
      );
    }
    disconnect() {}
    unobserve() {}
    takeRecords() {
      return [];
    }
  };
}

function renderFlow() {
  render(<DeleteAccountFlow source="settings" open onOpenChange={() => {}} />);
}

function footerClasses() {
  return screen.getByTestId("modal-footer").className.split(/\s+/);
}

beforeEach(() => {
  mockAccountDeletionAPI();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("DeleteAccountFlow footer divider", () => {
  test("hides the divider when the newest of several queued reports has the end on screen", () => {
    vi.stubGlobal("IntersectionObserver", reportsInOneCall(false, true));

    renderFlow();

    expect(footerClasses()).toContain("border-transparent");
    expect(footerClasses()).not.toContain("border-separator");
  });

  test("shows the divider when the newest of several queued reports has the end off screen", () => {
    vi.stubGlobal("IntersectionObserver", reportsInOneCall(true, false));

    renderFlow();

    expect(footerClasses()).toContain("border-separator");
    expect(footerClasses()).not.toContain("border-transparent");
  });
});
