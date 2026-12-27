import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";

import OtherAccountPage from "../page";

const mockUseAuth = vi.hoisted(() => vi.fn());
const mockLogOut = vi.hoisted(() => vi.fn());
const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/lib/auth/hooks/useAuth", () => ({ useAuth: mockUseAuth }));
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: mockToast, dismiss: vi.fn() }),
}));

function answerAuth(user: { id: string; email: string } | null) {
  mockUseAuth.mockReturnValue({
    user,
    isLoggedIn: Boolean(user),
    isUserLoading: false,
    logOut: mockLogOut,
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  answerAuth({ id: "user-bob", email: "bob@other.test" });
});

afterEach(() => {
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

describe("a link for another account", () => {
  it("says which account is signed in, and that the link needs a sign-out", () => {
    render(<OtherAccountPage />);

    expect(
      screen.getByRole("heading", { name: "This link is for another account" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "You're still signed in as bob@other.test. If you didn't ask for this link, you can ignore it.",
      ),
    ).toBeDefined();
    expect(
      screen.getByText("To use it, sign out, then open the link again."),
    ).toBeDefined();
    expect(
      screen.getByRole("link", { name: "Go to AutoGPT" }).getAttribute("href"),
    ).toBe("/home");
    expect(mockLogOut).not.toHaveBeenCalled();
  });

  it("signs out on request, then says to open the link again", async () => {
    mockLogOut.mockImplementation(async () => answerAuth(null));
    render(<OtherAccountPage />);

    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));

    expect(
      await screen.findByRole("heading", { name: "You're signed out" }),
    ).toBeDefined();
    expect(
      screen.getByText("Open the link in your email again to use it."),
    ).toBeDefined();
  });

  it("doesn't say anyone is signed out when the session check got no answer", () => {
    answerAuth(null);
    useAuthStore.setState({ user: null, hasLoadedUser: true });

    render(<OtherAccountPage />);

    expect(
      screen.getByRole("heading", { name: "We couldn't load your account" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("heading", { name: "You're signed out" }),
    ).toBeNull();
  });

  it("stays signed in and says so when the sign-out fails", async () => {
    mockLogOut.mockRejectedValue(new Error("offline"));
    render(<OtherAccountPage />);

    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));

    await vi.waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Couldn't sign you out" }),
      ),
    );
    await vi.waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: "Sign out" })
          .hasAttribute("disabled"),
      ).toBe(false),
    );
    expect(
      await screen.findByRole("heading", {
        name: "This link is for another account",
      }),
    ).toBeDefined();
  });
});
