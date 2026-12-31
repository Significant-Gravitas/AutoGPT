import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import OrgInvitePage from "../page";

const TOKEN = "3b2f8f0e-6a1d-4b7e-9c61-2f0e8a7d5c11";

const { getCurrentUser } = vi.hoisted(() => ({ getCurrentUser: vi.fn() }));
vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getCurrentUser,
  validateSession: async () => ({ user: null, isValid: false }),
}));
vi.mock("next/navigation", () => {
  const router = { push: vi.fn(), replace: vi.fn(), refresh: vi.fn() };
  return {
    useParams: () => ({ token: TOKEN }),
    usePathname: () => `/org/invite/${TOKEN}`,
    useRouter: () => router,
    useSearchParams: () => new URLSearchParams(),
  };
});

beforeEach(() => {
  useAuthStore.setState(useAuthStore.getInitialState(), true);
  getCurrentUser.mockReset().mockResolvedValue({ user: null });
});

// Takes the store's listeners off the window and the document again.
afterEach(() => useAuthStore.getState().cleanup());

// Anything on the page that reads the session, as the form itself does. With
// nobody signed in, each one that mounts has the store check again.
function LateReader() {
  useAuth();
  return null;
}

function invitation(isLateReaderHere = false) {
  return (
    <NuqsTestingAdapter>
      <OrgInvitePage />
      {isLateReaderHere ? <LateReader /> : null}
    </NuqsTestingAdapter>
  );
}

it("keeps the form, and what is typed in it, while the session is checked again", async () => {
  const { rerender } = render(invitation());
  const email = await screen.findByLabelText<HTMLInputElement>("Email");
  await waitFor(() =>
    expect(useAuthStore.getState().initializationPromise).toBeNull(),
  );
  const field = screen.getByLabelText<HTMLInputElement>("Email");
  expect(field).toBe(email);
  await expectTypingKept(field, "mei@acme.test");

  let answer = (_: { user: null }) => {};
  getCurrentUser.mockReturnValue(
    new Promise((resolve) => {
      answer = resolve;
    }),
  );
  rerender(invitation(true));
  await waitFor(() => expect(useAuthStore.getState().isUserLoading).toBe(true));
  expect(screen.getByLabelText("Email")).toBe(field);

  answer({ user: null });
  await waitFor(() =>
    expect(useAuthStore.getState().isUserLoading).toBe(false),
  );
  expect(screen.getByLabelText("Email")).toBe(field);
  expect(field.value).toBe("mei@acme.test");
});
