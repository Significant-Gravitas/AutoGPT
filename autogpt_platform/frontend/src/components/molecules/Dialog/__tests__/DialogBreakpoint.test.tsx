import { act, cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderToString } from "react-dom/server";
import { afterEach, describe, expect, test, vi } from "vitest";
import { Dialog } from "../Dialog";

// A dialog is a modal from the lg breakpoint (1024 px) up and a drawer below
// it. happy-dom starts 1024 px wide.
const startWidth = window.innerWidth;

function setWindowWidth(width: number) {
  act(() => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: width,
    });
    window.dispatchEvent(new Event("resize"));
  });
}

afterEach(() => {
  cleanup();
  setWindowWidth(startWidth);
});

interface Props {
  isOpen: boolean;
}

function NoteDialog({ isOpen }: Props) {
  return (
    <Dialog title="Notes" controlled={{ isOpen, set: vi.fn() }}>
      <Dialog.Content>
        <input aria-label="Note" />
      </Dialog.Content>
    </Dialog>
  );
}

function isDrawer() {
  return screen
    .getByRole("dialog", { name: "Notes" })
    .hasAttribute("data-vaul-drawer");
}

describe("a dialog as the window crosses the lg breakpoint", () => {
  test("an open dialog keeps its form, and what was typed in it, and takes the screen's form when opened again", async () => {
    setWindowWidth(1280);
    const { rerender } = render(<NoteDialog isOpen />);
    expect(isDrawer()).toBe(false);
    await userEvent.type(screen.getByLabelText("Note"), "hello");

    setWindowWidth(800);
    expect(isDrawer()).toBe(false);
    expect(screen.getByLabelText("Note")).toHaveProperty("value", "hello");

    rerender(<NoteDialog isOpen={false} />);
    rerender(<NoteDialog isOpen />);
    expect(isDrawer()).toBe(true);
  });

  test("a dialog that mounts open on a narrow screen opens as a drawer, and stays one as the window widens", () => {
    setWindowWidth(390);
    render(<NoteDialog isOpen />);
    expect(isDrawer()).toBe(true);

    setWindowWidth(1280);
    expect(isDrawer()).toBe(true);
  });

  test("a drawer still open as the window widens closes as a drawer", () => {
    setWindowWidth(390);
    const { rerender } = render(<NoteDialog isOpen />);
    const drawer = screen.getByRole("dialog", { name: "Notes" });
    expect(drawer.hasAttribute("data-vaul-drawer")).toBe(true);

    setWindowWidth(1280);
    rerender(<NoteDialog isOpen={false} />);

    // Closing in place, not swapped for a modal before it has closed
    expect(drawer.getAttribute("data-state")).toBe("closed");
  });

  test("a dialog open in the server's HTML takes the screen's form once the page hydrates", async () => {
    // The server can't measure the screen and renders for a large one
    const container = document.createElement("div");
    container.innerHTML = renderToString(<NoteDialog isOpen />);
    document.body.appendChild(container);

    setWindowWidth(390);
    render(<NoteDialog isOpen />, { container, hydrate: true });

    expect(await screen.findByRole("dialog", { name: "Notes" })).toBeDefined();
    expect(isDrawer()).toBe(true);
  });
});
