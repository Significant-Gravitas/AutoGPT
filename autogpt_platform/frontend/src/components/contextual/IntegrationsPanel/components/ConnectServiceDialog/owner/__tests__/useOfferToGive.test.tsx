import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { toast as sonner } from "sonner";
import { afterEach, expect, it, vi } from "vitest";

import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Toaster } from "@/components/molecules/Toast/toaster";

import { useOfferToGive } from "../useOfferToGive";

vi.mock("@/lib/hooks/useBreakpoint", () => ({
  useBreakpoint: () => "lg",
  isLargeScreen: () => true,
}));

const OWN = {
  id: "mine",
  provider: "google",
  type: "oauth2" as const,
  title: "nadia@acme.test",
  username: "nadia@acme.test",
  scopes: null,
  host: null,
  is_managed: false,
};
const DESIGN = {
  kind: "team" as const,
  id: "team-design",
  name: "Design",
  memberCount: 3,
};

function Page({ provider }: { provider: string }) {
  const { sayTheirs, offer } = useOfferToGive();
  const giving = {
    credential: { ...OWN, provider },
    orgID: "org-acme",
    owner: DESIGN,
  };
  return (
    <>
      <button
        onClick={() =>
          sayTheirs(giving, {
            title: "Design didn't get it",
            description: "It stays yours.",
            orGive: "It stays yours, or give this one.",
          })
        }
      >
        Sign in
      </button>
      <Dialog
        title="Give it?"
        controlled={{
          isOpen: offer.isOpen,
          set: (isOpen) => {
            if (!isOpen) offer.close();
          },
        }}
      >
        <Dialog.Content>What it means</Dialog.Content>
      </Dialog>
    </>
  );
}

function signIn(provider = "google") {
  const withPage = (isOpen: boolean) => (
    <>
      {isOpen ? <Page provider={provider} /> : null}
      <Toaster />
    </>
  );
  const { rerender } = render(withPage(true));
  const press = () =>
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  press();
  return { press, leave: () => rerender(withPage(false)) };
}

const messages = () => screen.queryAllByText("Design didn't get it");
const button = () => screen.queryByRole("button", { name: "Give this one…" });

afterEach(() => void sonner.dismiss());

it("opens the dialog from the message, which takes its own leave", async () => {
  signIn();
  const opener = screen.getByRole("button", { name: "Sign in" });
  opener.focus();
  await userEvent.click(
    await screen.findByRole("button", { name: "Give this one…" }),
  );
  await waitFor(() => expect(messages()).toHaveLength(0));
  // The message gives focus back to the page, which isn't leaving the dialog.
  expect(screen.getByRole("dialog", { name: "Give it?" })).toBeDefined();
  await userEvent.keyboard("{Escape}");
  await waitFor(() => expect(document.activeElement).toBe(opener));
});

it("leaves one message, without its button, once the page is left", async () => {
  const { press, leave } = signIn();
  await waitFor(() => expect(button()).not.toBeNull());
  press();
  leave();
  await waitFor(() => expect(button()).toBeNull());
  expect(screen.getByText("It stays yours.")).toBeDefined();
  expect(messages()).toHaveLength(1);
});

it("doesn't bring back a message that was closed", async () => {
  const { leave } = signIn();
  const [message] = await screen.findAllByText("Design didn't get it");
  fireEvent.click(
    message
      .closest("[data-sonner-toast]")!
      .querySelector("[data-close-button]")!,
  );
  await waitFor(() => expect(messages()).toHaveLength(0));
  leave();
  await new Promise((resolve) => setTimeout(resolve, 50));
  expect(messages()).toHaveLength(0);
});

it("offers nothing for what can't be given", async () => {
  signIn("codex");
  expect(await screen.findByText("It stays yours.")).toBeDefined();
  expect(button()).toBeNull();
});
