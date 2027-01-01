import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  getGetOauthGetOauthAppInfoMockHandler200,
  getPostOauthAuthorizeMockHandler200,
} from "@/app/api/__generated__/endpoints/oauth/oauth.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import AuthorizePage from "../page";

// The sign-out itself is the auth store's (page.test.tsx runs the real one);
// here it is held or refused, to see what the page does meanwhile.
const mockLogOut = vi.hoisted(() => vi.fn());
const mockToast = vi.hoisted(() => vi.fn());

const QUERY =
  "client_id=client-1&redirect_uri=https%3A%2F%2Fapp.example.com%2Fcallback&scope=IDENTITY&state=state-1&code_challenge=challenge";
const PAGE = `http://localhost/auth/authorize?${QUERY}`;
const realLocation = Object.getOwnPropertyDescriptor(window, "location")!;

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "person@example.com" },
    isLoggedIn: true,
    isUserLoading: false,
    logOut: mockLogOut,
  }),
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: mockToast, dismiss: vi.fn() }),
}));

vi.mock("next/navigation", () => ({
  usePathname: () => "/auth/authorize",
  useRouter: () => ({
    back: vi.fn(),
    forward: vi.fn(),
    prefetch: vi.fn(),
    push: vi.fn(),
    refresh: vi.fn(),
    replace: vi.fn(),
  }),
  useSearchParams: () => new URLSearchParams(QUERY),
}));

beforeEach(() => {
  vi.clearAllMocks();
  useAuthStore.setState({
    user: { id: "user-1", email: "person@example.com" } as never,
  });
  Object.defineProperty(window, "location", {
    configurable: true,
    value: { href: PAGE, pathname: "/auth/authorize", search: `?${QUERY}` },
  });
  server.use(
    getGetOauthGetOauthAppInfoMockHandler200({
      name: "Example App",
      scopes: ["IDENTITY"],
      self_registered: false,
    }),
  );
});

afterEach(() => {
  cleanup();
  useAuthStore.setState({ user: null });
  Object.defineProperty(window, "location", realLocation);
});

describe("Logging out on an app's approval page", () => {
  test("takes no approval, refusal or second log-out while the sign-out is on its way", async () => {
    let finishSignOut = () => {};
    mockLogOut.mockReturnValue(
      new Promise<void>((resolve) => {
        finishSignOut = resolve;
      }),
    );

    render(<AuthorizePage />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Not you? Log out" }),
    );

    await waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: "Authorize" })
          .hasAttribute("disabled"),
      ).toBe(true),
    );
    expect(
      screen.getByRole("button", { name: "Deny" }).hasAttribute("disabled"),
    ).toBe(true);
    expect(
      screen
        .getByRole("button", { name: "Not you? Log out" })
        .hasAttribute("disabled"),
    ).toBe(true);
    finishSignOut();
    await waitFor(() =>
      expect(window.location.href).toBe(
        `/login?next=${encodeURIComponent(`/auth/authorize?${QUERY}`)}`,
      ),
    );
  });

  test("stays on the approval, still signed in, when the sign-out doesn't go through", async () => {
    mockLogOut.mockRejectedValue(new Error("offline"));

    render(<AuthorizePage />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Not you? Log out" }),
    );

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Couldn't sign you out",
          variant: "destructive",
        }),
      ),
    );
    expect(window.location.href).toBe(PAGE);
    expect(screen.getByText("Signed in as").textContent).toBe(
      "Signed in as person@example.com",
    );
    await waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: "Not you? Log out" })
          .hasAttribute("disabled"),
      ).toBe(false),
    );
    expect(
      screen
        .getByRole("button", { name: "Authorize" })
        .hasAttribute("disabled"),
    ).toBe(false);
    expect(
      screen.getByRole("button", { name: "Deny" }).hasAttribute("disabled"),
    ).toBe(false);
  });

  test("offers no log-out while an approval is on its way", async () => {
    const approved = "https://app.example.com/callback?code=code-1";
    let finishApproval = () => {};
    const approvalHeld = new Promise<void>((resolve) => {
      finishApproval = resolve;
    });
    server.use(
      getPostOauthAuthorizeMockHandler200(async () => {
        await approvalHeld;
        return { redirect_url: approved };
      }),
    );

    render(<AuthorizePage />);
    fireEvent.click(await screen.findByRole("button", { name: "Authorize" }));

    try {
      await waitFor(() =>
        expect(
          screen
            .getByRole("button", { name: "Not you? Log out" })
            .hasAttribute("disabled"),
        ).toBe(true),
      );
    } finally {
      finishApproval();
      await waitFor(() => expect(window.location.href).toBe(approved));
    }
  });
});
