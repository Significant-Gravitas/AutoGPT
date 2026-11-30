import { waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

// A tab left open across a deploy that changed the server's action IDs: its
// sign-out action is one the server no longer knows. The store, useAuth and
// the reload guard run as shipped; only the sign-out action is faked.

const serverLogout = vi.hoisted(() => vi.fn());
vi.mock("@/lib/auth/actions", () => ({
  serverLogout,
  getWebSocketToken: () => Promise.resolve({ token: null }),
}));
const pageToast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: pageToast, dismiss: vi.fn(), toasts: [] }),
}));
const replace = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", () => ({
  useRouter: () => ({
    replace,
    push: vi.fn(),
    refresh: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
  }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => "/logout",
}));

const nativeReload = Object.getOwnPropertyDescriptor(window.location, "reload");
const reload = vi.fn();

function notFoundOnTheServer() {
  return Object.assign(new Error("Server Action was not found"), {
    name: "UnrecognizedActionError",
  });
}

// A page load: fresh modules, so a fresh store and reload guard, while
// sessionStorage, where the guard keeps its time, carries over.
async function loadLogoutPage() {
  vi.resetModules();
  const [{ render, cleanup }, { default: LogoutPage }] = await Promise.all([
    import("@/tests/integrations/test-utils"),
    import("../page"),
  ]);
  render(<LogoutPage />);
  return cleanup;
}

beforeEach(() => {
  sessionStorage.clear();
  window.history.replaceState({}, "", "/logout");
  Object.defineProperty(window.location, "reload", {
    configurable: true,
    value: reload,
  });
});

afterEach(() => {
  if (nativeReload) {
    Object.defineProperty(window.location, "reload", nativeReload);
  }
  window.history.replaceState({}, "", "/");
  vi.clearAllMocks();
});

describe("signing out of a tab left open across a deploy", () => {
  test("reloads onto the new build once, and the reloaded page signs out", async () => {
    serverLogout.mockRejectedValue(notFoundOnTheServer());
    const leaveOldPage = await loadLogoutPage();

    await waitFor(() => expect(reload).toHaveBeenCalledTimes(1));
    // Not retried: the same action won't start working on a second try.
    expect(serverLogout).toHaveBeenCalledTimes(1);
    expect(replace).not.toHaveBeenCalled();
    expect(pageToast).not.toHaveBeenCalled();
    leaveOldPage();

    // The reloaded page runs the new build, whose action the server knows.
    serverLogout.mockResolvedValue({ success: true });
    await loadLogoutPage();

    await waitFor(() => expect(replace).toHaveBeenCalledWith("/login"), {
      timeout: 3_000,
    });
    expect(serverLogout).toHaveBeenCalledTimes(2);
    expect(reload).toHaveBeenCalledTimes(1);
  });
});
