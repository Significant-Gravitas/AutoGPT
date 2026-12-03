import {
  act,
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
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

function TriggeredNoteDialog() {
  return (
    <Dialog title="Notes">
      <Dialog.Trigger>
        <button>Open notes</button>
      </Dialog.Trigger>
      <Dialog.Content>
        <input aria-label="Note" />
      </Dialog.Content>
    </Dialog>
  );
}

function getTrigger() {
  // Hidden from the accessibility tree while the dialog is open
  return screen.getByRole("button", { name: "Open notes", hidden: true });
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
    expect(drawer.isConnected).toBe(true);
    expect(drawer.getAttribute("data-state")).toBe("closed");
  });

  test("a drawer opened again before it has finished closing is the same drawer, with what was typed in it", async () => {
    setWindowWidth(390);
    const { rerender } = render(<NoteDialog isOpen />);
    await userEvent.type(screen.getByLabelText("Note"), "hello");

    setWindowWidth(1280);
    rerender(<NoteDialog isOpen={false} />);
    // Still closing: vaul keeps the drawer until its closing animation ends
    rerender(<NoteDialog isOpen />);

    expect(isDrawer()).toBe(true);
    expect(screen.getByLabelText("Note")).toHaveProperty("value", "hello");
  });

  test("a forced-open dialog keeps its form, and what was typed in it", async () => {
    setWindowWidth(1280);
    render(
      <Dialog title="Notes" forceOpen>
        <Dialog.Content>
          <input aria-label="Note" />
        </Dialog.Content>
      </Dialog>,
    );
    await userEvent.type(screen.getByLabelText("Note"), "hello");

    setWindowWidth(800);
    expect(isDrawer()).toBe(false);
    expect(screen.getByLabelText("Note")).toHaveProperty("value", "hello");
  });

  test.each([
    ["while it is closed", false],
    ["while it is open", true],
  ])(
    "a closed dialog takes the screen's form, so opening it leaves the button that opens it in place, when the window narrows %s",
    async (_, crossWhileOpen) => {
      const user = userEvent.setup();
      setWindowWidth(1280);
      render(<TriggeredNoteDialog />);
      await user.click(getTrigger());
      await screen.findByRole("dialog", { name: "Notes" });
      expect(isDrawer()).toBe(false);

      if (crossWhileOpen) setWindowWidth(800);
      await user.keyboard("{Escape}");
      await waitFor(() =>
        expect(screen.queryByRole("dialog", { name: "Notes" })).toBeNull(),
      );
      if (!crossWhileOpen) setWindowWidth(800);

      const trigger = getTrigger();
      await user.click(trigger);
      const drawer = await screen.findByRole("dialog", { name: "Notes" });
      expect(isDrawer()).toBe(true);
      // Swapping its form as it opened would have remounted the button
      expect(getTrigger()).toBe(trigger);
      await waitFor(() =>
        expect(document.activeElement).toBe(
          within(drawer).getByRole("button", { name: "Close" }),
        ),
      );
    },
  );

  test("a dialog open while the page hydrates takes the screen's form", async () => {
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
