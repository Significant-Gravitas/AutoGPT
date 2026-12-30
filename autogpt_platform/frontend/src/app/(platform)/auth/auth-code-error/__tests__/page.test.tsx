import { afterEach, describe, expect, test, vi } from "vitest";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import AuthErrorPage from "../page";

const push = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push, replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => "/auth/auth-code-error",
}));

const REFUSED_SIGN_UP =
  "#error=access_denied&error_code=P0001&error_description=The+email+address+is+not+allowed+to+register";

describe("AuthErrorPage", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    window.location.hash = "";
    push.mockReset();
  });

  test.each([
    ["CLOUD", "We couldn't sign you up"],
    ["LOCAL", "This email can't sign up here"],
  ])(
    "a refused sign-up (%s) explains itself and goes back to login",
    async (behaveAs, heading) => {
      vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", behaveAs);
      window.location.hash = REFUSED_SIGN_UP;
      render(<AuthErrorPage />);

      expect(await screen.findByText(heading)).toBeDefined();
      fireEvent.click(screen.getByRole("button", { name: "Back to Login" }));
      expect(push).toHaveBeenCalledWith("/login");
    },
  );
});
