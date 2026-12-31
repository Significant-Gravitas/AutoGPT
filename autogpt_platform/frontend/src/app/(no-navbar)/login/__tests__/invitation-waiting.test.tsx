import { beforeEach, describe, expect, it, vi } from "vitest";

import { render, screen } from "@/tests/integrations/test-utils";

import LoginPage from "../page";

const navigation = vi.hoisted(() => ({ search: "" }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(navigation.search),
  usePathname: () => "/login",
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isLoggedIn: false, isUserLoading: false }),
}));

const INVITE = "/org/invite/3b2f8f0e-6a1d-4b7e-9c61-2f0e8a7d5c11";

function signUpHref() {
  return screen.getByRole("link", { name: "Sign up" }).getAttribute("href");
}

describe("the login page for an invitation", () => {
  beforeEach(() => {
    navigation.search = "";
  });

  it("says an invitation waits, and signs up on its own page", () => {
    navigation.search = `next=${encodeURIComponent(INVITE)}`;
    render(<LoginPage />);

    expect(screen.getByText("An invitation is waiting.")).toBeDefined();
    expect(signUpHref()).toBe(INVITE);
  });

  it.each(["", "next=%2Flibrary", "next=%2F%2Fevil.test%2Forg%2Finvite%2Fx"])(
    "says nothing of one otherwise: %s",
    (search) => {
      navigation.search = search;
      render(<LoginPage />);

      expect(screen.queryByText("An invitation is waiting.")).toBeNull();
      expect(signUpHref()).toMatch(/^\/signup/);
    },
  );
});
