import { renderToString } from "react-dom/server";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import ResetPasswordPage from "../page";

const location = vi.hoisted(() => ({ search: "" }));
const mockSendResetEmail = vi.hoisted(() => vi.fn());
const mockChangePassword = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(location.search),
  usePathname: () => "/reset-password",
}));

vi.mock("../actions", () => ({
  sendResetEmail: mockSendResetEmail,
  changePassword: mockChangePassword,
}));

const serverContainers: HTMLElement[] = [];

// The server's HTML in the document, as a browser shows it before the app's
// JavaScript has run: a submit then would be the browser's own GET, which
// puts what was typed in the URL.
function showServerHTML() {
  const container = document.createElement("div");
  container.innerHTML = renderToString(<ResetPasswordPage />);
  document.body.appendChild(container);
  serverContainers.push(container);
  return container;
}

function typeBeforeHydration(container: HTMLElement, id: string, text: string) {
  const input = container.querySelector<HTMLInputElement>(`#${id}`);
  if (!input) throw new Error(`the server HTML has no #${id} field`);
  input.value = text;
}

function button(name: string) {
  return screen.getByRole("button", { name });
}

describe("ResetPasswordPage first paint", () => {
  beforeEach(() => {
    location.search = "";
    mockSendResetEmail.mockReset();
    mockSendResetEmail.mockResolvedValue(undefined);
    mockChangePassword.mockReset();
    mockChangePassword.mockResolvedValue(undefined);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    for (const container of serverContainers.splice(0)) container.remove();
  });

  // A submit that comes anyway, such as a password manager's, posts.
  test("the email form is in the server HTML, not yet submittable", () => {
    showServerHTML();

    expect(screen.getByLabelText("Email")).toBeDefined();
    expect(button("Send reset email").hasAttribute("disabled")).toBe(true);
    expect(button("Send reset email").closest("form")?.method).toBe("post");
  });

  test("a reset link's password form is in the server HTML, not yet submittable", () => {
    location.search = "?token=reset-token";
    showServerHTML();

    expect(screen.getByLabelText("Confirm Password")).toBeDefined();
    expect(button("Update password").hasAttribute("disabled")).toBe(true);
    expect(button("Update password").closest("form")?.method).toBe("post");
  });

  test("sends the reset email to the address typed before the page hydrated", async () => {
    const container = showServerHTML();
    typeBeforeHydration(container, "email", "early@example.com");
    const consoleError = vi.spyOn(console, "error");

    render(<ResetPasswordPage />, { container, hydrate: true });

    await waitFor(() =>
      expect(button("Send reset email").hasAttribute("disabled")).toBe(false),
    );
    fireEvent.click(button("Send reset email"));

    await waitFor(() =>
      expect(mockSendResetEmail).toHaveBeenCalledWith("early@example.com"),
    );
    expect(consoleError.mock.calls.flat().join(" ")).not.toMatch(/hydrat/i);
  });

  test("sets the password typed before the page hydrated, for the link's token", async () => {
    location.search = "?token=reset-token";
    const container = showServerHTML();
    typeBeforeHydration(container, "password", "Typed-before-js-1");
    typeBeforeHydration(container, "confirmPassword", "Typed-before-js-1");
    const consoleError = vi.spyOn(console, "error");

    render(<ResetPasswordPage />, { container, hydrate: true });

    await waitFor(() =>
      expect(button("Update password").hasAttribute("disabled")).toBe(false),
    );
    fireEvent.click(button("Update password"));

    await waitFor(() =>
      expect(mockChangePassword).toHaveBeenCalledWith(
        "Typed-before-js-1",
        "reset-token",
      ),
    );
    expect(consoleError.mock.calls.flat().join(" ")).not.toMatch(/hydrat/i);
  });
});
