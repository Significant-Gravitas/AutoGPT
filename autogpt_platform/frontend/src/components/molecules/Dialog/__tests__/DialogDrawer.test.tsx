import { describe, expect, test, vi } from "vitest";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { Dialog } from "../Dialog";

vi.mock("@/lib/hooks/useBreakpoint", () => ({
  useBreakpoint: () => "sm",
  isLargeScreen: () => false,
}));

function renderDrawerDialog({
  title,
  controlled,
}: {
  title?: string;
  controlled?: { isOpen: boolean; set: (open: boolean) => void };
}) {
  return render(
    <Dialog
      title={title}
      controlled={controlled ?? { isOpen: true, set: vi.fn() }}
    >
      <Dialog.Content>
        <p>Drawer body</p>
      </Dialog.Content>
    </Dialog>,
  );
}

describe("Dialog as Drawer (small screen)", () => {
  test("renders visible title when title prop is provided", () => {
    renderDrawerDialog({ title: "Drawer Title" });

    const dialog = screen.getByRole("dialog");
    const heading = within(dialog).getByRole("heading", {
      name: "Drawer Title",
    });
    expect(heading).toBeDefined();
    expect(heading.classList.contains("sr-only")).toBe(false);
  });

  test("renders sr-only fallback title when no title prop is provided", () => {
    renderDrawerDialog({});

    const dialog = screen.getByRole("dialog");
    const fallback = within(dialog).getByRole("heading", { name: "Dialog" });
    expect(fallback).toBeDefined();
    expect(fallback.classList.contains("sr-only")).toBe(true);
  });

  test("renders sr-only fallback when title is empty string", () => {
    renderDrawerDialog({ title: "" });

    const dialog = screen.getByRole("dialog");
    const fallback = within(dialog).getByRole("heading", { name: "Dialog" });
    expect(fallback).toBeDefined();
    expect(fallback.classList.contains("sr-only")).toBe(true);
  });

  test("renders close button when not force open", () => {
    renderDrawerDialog({ title: "Test" });

    const dialog = screen.getByRole("dialog");
    const closeButton = within(dialog).getByLabelText("Close");
    expect(closeButton).toBeDefined();
  });

  // A drawer that follows a finger captures its pointer first.
  test.each([
    [{}, 1],
    [{ forceOpen: true }, 0],
    [{ isDismissible: false }, 0],
  ])("can be swiped unless it is held open (%o)", (held, captures) => {
    const capture = vi.fn();
    Object.defineProperty(Element.prototype, "setPointerCapture", {
      configurable: true,
      value: capture,
    });
    try {
      render(
        <Dialog
          title="Sending"
          {...held}
          controlled={{ isOpen: true, set: vi.fn() }}
        >
          <Dialog.Content>
            <p>Drawer body</p>
          </Dialog.Content>
        </Dialog>,
      );
      fireEvent.pointerDown(screen.getByText("Drawer body"));
      expect(capture).toHaveBeenCalledTimes(captures);
    } finally {
      Reflect.deleteProperty(Element.prototype, "setPointerCapture");
    }
  });

  // As the modal above lg does, or focus stays on the page behind it (#17607)
  test("moves focus to its close button as it opens", async () => {
    const opener = focusOpener();

    renderOpenDrawer();

    const dialog = screen.getByRole("dialog");
    const close = within(dialog).getByRole("button", { name: "Close" });
    await waitFor(() => expect(document.activeElement).toBe(close));
    opener.remove();
  });
});

function focusOpener() {
  const opener = document.createElement("button");
  document.body.appendChild(opener);
  opener.focus();
  return opener;
}

function renderOpenDrawer() {
  return render(
    <Dialog title="Drawer" controlled={{ isOpen: true, set: vi.fn() }}>
      <Dialog.Content>
        <p>Drawer body</p>
      </Dialog.Content>
    </Dialog>,
  );
}
