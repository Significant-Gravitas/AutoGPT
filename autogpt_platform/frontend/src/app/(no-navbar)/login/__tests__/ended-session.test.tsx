import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { SessionCookieProvider } from "@/components/auth/SessionCookieProvider";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import LoginPage from "../page";

const { getCurrentUser } = vi.hoisted(() => ({ getCurrentUser: vi.fn() }));
vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getCurrentUser,
  validateSession: async () => ({ user: null, isValid: false }),
}));

beforeEach(() => {
  useAuthStore.setState(useAuthStore.getInitialState(), true);
  getCurrentUser.mockReset().mockResolvedValue({ user: null });
});

// Takes the store's listeners off the window and the document again.
afterEach(() => useAuthStore.getState().cleanup());

// The browser still holds the cookie of a session that has ended, and the
// person comes from another page of the app, which knows nobody is signed in.
it("keeps the form, and what is typed in it, while the session is checked again", async () => {
  useAuthStore.setState({ isUserLoading: false, hasLoadedUser: false });
  let answer = (_: { user: null }) => {};
  getCurrentUser.mockReturnValue(
    new Promise((resolve) => {
      answer = resolve;
    }),
  );
  render(
    <SessionCookieProvider hasSessionCookie>
      <LoginPage />
    </SessionCookieProvider>,
  );
  await waitFor(() => expect(useAuthStore.getState().isUserLoading).toBe(true));
  const field = screen.getByLabelText<HTMLInputElement>("Email");
  await expectTypingKept(field, "mei@acme.test");

  answer({ user: null });
  await waitFor(() =>
    expect(useAuthStore.getState().isUserLoading).toBe(false),
  );
  expect(screen.getByLabelText("Email")).toBe(field);
  expect(field.value).toBe("mei@acme.test");
});
