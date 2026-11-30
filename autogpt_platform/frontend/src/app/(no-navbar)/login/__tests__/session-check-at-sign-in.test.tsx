import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import LoginPage from "../page";

// The store, useAuth and the reload guard run as shipped; the login action
// and the server's answers are faked.

const loginAction = vi.hoisted(() => vi.fn());
vi.mock("../actions", () => ({ login: loginAction }));
vi.mock("@/lib/auth/actions", () => ({
  serverLogout: vi.fn(),
  getWebSocketToken: () => Promise.resolve({ token: null }),
}));
vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));
const pageToast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useToast: () => ({ toasts: [], toast: pageToast, dismiss: vi.fn() }),
}));
vi.mock("next/navigation", () => ({
  useRouter: () => ({
    replace: vi.fn(),
    push: vi.fn(),
    refresh: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
  }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => "/login",
}));

const nativeReload = Object.getOwnPropertyDescriptor(window.location, "reload");
const reload = vi.fn();
let slowAnswer = Promise.withResolvers<void>();
let validations: Request[] = [];

beforeEach(() => {
  slowAnswer = Promise.withResolvers<void>();
  validations = [];
  sessionStorage.clear();
  vi.spyOn(console, "warn").mockImplementation(() => undefined);
  Object.defineProperty(window.location, "reload", {
    configurable: true,
    value: reload,
  });
  // Start-up's fallback check is still out when the user signs in.
  server.use(
    http.post("*/api/auth/session/validate", async ({ request }) => {
      validations.push(request);
      await slowAnswer.promise;
      return HttpResponse.json({ user: null, isValid: false });
    }),
  );
});

afterEach(() => {
  slowAnswer.resolve();
  if (nativeReload) {
    Object.defineProperty(window.location, "reload", nativeReload);
  }
  vi.restoreAllMocks();
  vi.clearAllMocks();
  useAuthStore.getState().cleanup();
  useAuthStore.setState({
    user: null,
    hasLoadedUser: false,
    isUserLoading: true,
    isValidating: false,
    initializationPromise: null,
    lastValidation: 0,
    routerRef: null,
    apiRef: null,
    currentPath: "",
    sessionEpoch: useAuthStore.getState().sessionEpoch + 1,
  });
});

async function signIn() {
  render(<LoginPage />);
  await waitFor(() => expect(validations).toHaveLength(1));
  fireEvent.change(screen.getByLabelText("Email"), {
    target: { value: "user@example.com" },
  });
  fireEvent.change(screen.getByLabelText("Password", { selector: "input" }), {
    target: { value: "hunter2-password" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Log in" }));
}

describe("signing in", () => {
  test("cancels the session check in flight, so its cookies can't land after the sign-in's", async () => {
    loginAction.mockResolvedValue({ success: false, error: "Wrong password" });

    await signIn();

    await waitFor(() => expect(loginAction).toHaveBeenCalledTimes(1));
    expect(validations[0].signal.aborted).toBe(true);
  });

  test("reloads once onto the new build when the server no longer knows the login action", async () => {
    loginAction.mockRejectedValue(
      Object.assign(new Error("Server Action was not found"), {
        name: "UnrecognizedActionError",
      }),
    );

    await signIn();

    await waitFor(() => expect(reload).toHaveBeenCalledTimes(1));
    expect(pageToast).not.toHaveBeenCalled();
  });
});
