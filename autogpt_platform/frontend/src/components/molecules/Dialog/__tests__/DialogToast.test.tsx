import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { toast } from "@/components/molecules/Toast/use-toast";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { toast as sonner } from "sonner";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Dialog } from "../Dialog";

const screenSize = vi.hoisted(() => ({ isLarge: true }));
vi.mock("@/lib/hooks/useBreakpoint", () => ({
  useBreakpoint: () => (screenSize.isLarge ? "lg" : "sm"),
  isLargeScreen: () => screenSize.isLarge,
}));

afterEach(() => void sonner.dismiss());

// What lies on top, and so takes a real press, only a browser knows:
// messages-over-dialogs.browser.spec.ts.
function press(element: Element) {
  fireEvent.pointerDown(element, { pointerType: "mouse" });
  fireEvent.click(element);
}

const form = <input aria-label="Name" defaultValue="Half a na" />;

describe.each([
  ["a dialog", true, false],
  ["a drawer", false, false],
  ["a sheet", true, true],
])("a message over %s", (_, isLarge, isSheet) => {
  async function openForm() {
    screenSize.isLarge = isLarge;
    const set = vi.fn();
    render(
      <>
        {isSheet ? (
          <Sheet open onOpenChange={set}>
            <SheetContent aria-describedby={undefined}>
              <SheetTitle>A form</SheetTitle>
              {form}
            </SheetContent>
          </Sheet>
        ) : (
          <Dialog title="A form" controlled={{ isOpen: true, set }}>
            <Dialog.Content>{form}</Dialog.Content>
          </Dialog>
        )}
        <Toaster />
      </>,
    );
    // Radix listens for a press outside from the next tick on.
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
    return set;
  }

  it.each([
    ["goes by itself", {}],
    ["has no end", { duration: Infinity }],
    ["isn't dismissable", { dismissable: false }],
  ])("that %s takes presses, and the form stays", async (_, lasting) => {
    const set = await openForm();
    const undo = vi.fn();
    act(() => {
      toast({
        title: "Saved",
        action: <button onClick={undo}>Undo</button>,
        ...lasting,
      });
    });
    const message = (await screen.findByText("Saved")).closest(
      "[data-sonner-toast]",
    )!;
    expect(message.classList.contains("pointer-events-auto")).toBe(true);

    press(screen.getByRole("button", { name: "Undo" }));
    expect(undo).toHaveBeenCalledOnce();
    press(message.querySelector("[data-close-button]")!);
    await waitFor(() => expect(screen.queryByText("Saved")).toBeNull());
    expect(set).not.toHaveBeenCalled();
    expect(screen.getByLabelText<HTMLInputElement>("Name").value).toBe(
      "Half a na",
    );

    // A press beside it still closes what is open.
    press(document.body);
    await waitFor(() => expect(set).toHaveBeenCalledWith(false));
  });

  it("is reached with Tab, and Escape leads back from it", async () => {
    const set = await openForm();
    act(() => {
      toast({ title: "Saved", action: <button>Undo</button> });
    });
    const undo = await screen.findByRole("button", { name: "Undo" });
    act(() => screen.getByLabelText("Name").focus());
    for (let i = 0; i < 6 && document.activeElement !== undo; i += 1) {
      await userEvent.tab();
    }
    expect(document.activeElement).toBe(undo);

    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("dialog").contains(document.activeElement)).toBe(
      true,
    );
    expect(set).not.toHaveBeenCalled();
    await userEvent.keyboard("{Escape}");
    expect(set).toHaveBeenCalledWith(false);
  });
});
