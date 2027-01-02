import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { describe, expect, test, vi } from "vitest";
import { Dialog } from "../Dialog";

// Below the lg breakpoint the same <Dialog> renders as a drawer. Escape has to
// behave the same in both, which it did not before: only DialogWrap carried the
// composition guard.
vi.mock("@/lib/hooks/useBreakpoint", () => ({
  useBreakpoint: () => "sm",
  isLargeScreen: () => false,
}));

function renderDrawer({
  forceOpen,
  set,
}: {
  forceOpen?: boolean;
  set: (open: boolean) => void;
}) {
  return render(
    <Dialog
      title="Test"
      forceOpen={forceOpen}
      controlled={{ isOpen: true, set }}
    >
      <Dialog.Content>
        <p>Drawer body</p>
      </Dialog.Content>
    </Dialog>,
  );
}

describe("Dialog rendered as a drawer", () => {
  test("renders the drawer variant", () => {
    renderDrawer({ set: vi.fn() });

    expect(screen.getByText("Drawer body")).toBeDefined();
  });

  test("does not close when Escape belongs to an IME composition", () => {
    const set = vi.fn();
    renderDrawer({ set });

    fireEvent.keyDown(document, { key: "Escape", isComposing: true });

    expect(set).not.toHaveBeenCalled();
  });

  test("keeps a force-open drawer open on Escape", () => {
    const set = vi.fn();
    renderDrawer({ forceOpen: true, set });

    fireEvent.keyDown(document, { key: "Escape" });

    expect(set).not.toHaveBeenCalled();
  });

  test("closes on a plain Escape keydown", () => {
    const set = vi.fn();
    renderDrawer({ set });

    fireEvent.keyDown(document, { key: "Escape" });

    expect(set).toHaveBeenCalledWith(false);
  });

  // A DropdownMenu that opened this drawer hands focus back to its trigger as
  // it closes; Radix vetoes that focus-outside, and the drawer must honour it.
  test("stays open when focus moves to an element outside it", () => {
    const set = vi.fn();
    render(<button type="button">Menu trigger</button>);
    renderDrawer({ set });

    act(() => screen.getByText("Menu trigger").focus());

    expect(set).not.toHaveBeenCalled();
  });

  test("closes on a click outside it", async () => {
    const set = vi.fn();
    renderDrawer({ set });
    // Radix attaches its outside-pointer listener one tick after mount.
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)));

    // Radix waits for the click that ends the press before dismissing.
    fireEvent.pointerDown(document.body);
    fireEvent.click(document.body);

    await waitFor(() => expect(set).toHaveBeenCalledWith(false));
  });

  test("associates an sr-only Description with constant text Dialog", () => {
    renderDrawer({ set: vi.fn() });

    const dialog = screen.getByRole("dialog");
    const descriptionId = dialog.getAttribute("aria-describedby");
    expect(descriptionId).toBeTruthy();
    const description = document.getElementById(descriptionId ?? "");
    expect(description?.textContent).toBe("Dialog");
    expect(description?.classList.contains("sr-only")).toBe(true);
  });
});
