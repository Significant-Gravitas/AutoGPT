import { Toaster } from "@/components/molecules/Toast/toaster";
import { toast } from "@/components/molecules/Toast/use-toast";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { toast as sonner } from "sonner";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Dialog } from "../Dialog";

const screenSize = vi.hoisted(() => ({ isLarge: true }));
vi.mock("@/lib/hooks/useBreakpoint", () => ({
  useBreakpoint: () => (screenSize.isLarge ? "lg" : "sm"),
  isLargeScreen: () => screenSize.isLarge,
}));

afterEach(() => void sonner.dismiss());

function press(element: Element) {
  fireEvent.pointerDown(element, { pointerType: "mouse" });
  fireEvent.click(element);
}

describe.each([
  ["a dialog", true],
  ["a drawer", false],
])("a message over %s", (_, isLarge) => {
  it.each([
    ["has no end", { duration: Infinity }],
    ["isn't dismissable", { dismissable: false }],
  ])("that %s can be closed, and the dialog stays open", async (_, lasting) => {
    screenSize.isLarge = isLarge;
    const set = vi.fn();
    render(
      <>
        <Dialog title="Choose your plan" controlled={{ isOpen: true, set }}>
          <Dialog.Content>Plans</Dialog.Content>
        </Dialog>
        <Toaster />
      </>,
    );
    // Radix listens for a press outside from the next tick on.
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
    act(() => {
      toast({ title: "You're no longer in Acme", ...lasting });
      toast({ title: "Saved" });
      toast({ title: "Put back", action: <button>Undo</button> });
    });
    const message = await screen.findByText("You're no longer in Acme");
    const shown = message.closest("[data-sonner-toast]")!;
    // The page behind an open dialog takes no pointer: this one does, and one
    // with a button. One that goes by itself still lets a press through to the
    // dialog.
    expect(shown.classList.contains("pointer-events-auto")).toBe(true);
    expect(
      screen
        .getByText("Saved")
        .closest("[data-sonner-toast]")!
        .classList.contains("pointer-events-auto"),
    ).toBe(false);
    expect(
      screen
        .getByText("Put back")
        .closest("[data-sonner-toast]")!
        .classList.contains("pointer-events-auto"),
    ).toBe(true);

    press(shown.querySelector("[data-close-button]")!);
    await waitFor(() =>
      expect(screen.queryByText("You're no longer in Acme")).toBeNull(),
    );
    expect(set).not.toHaveBeenCalled();
    expect(screen.getByRole("dialog")).toBeDefined();

    // A press beside it still closes the dialog.
    press(document.body);
    await waitFor(() => expect(set).toHaveBeenCalledWith(false));
  });
});
