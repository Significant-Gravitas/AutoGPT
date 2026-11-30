import {
  act,
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useEffect, useRef, useState } from "react";
import { afterEach, describe, expect, test } from "vitest";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { Dialog } from "../Dialog";

// A dialog is a modal from the lg breakpoint (1024 px) up and a drawer below
const MODAL_WIDTH = 1280;
const DRAWER_WIDTH = 390;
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

const forms = [
  ["a modal", MODAL_WIDTH],
  ["a drawer", DRAWER_WIDTH],
] as const;

interface Props {
  autoFocus?: boolean;
}

function TriggeredNotes({ autoFocus }: Props) {
  return (
    <Dialog title="Notes" autoFocus={autoFocus}>
      <Dialog.Trigger>
        <button>Open notes</button>
      </Dialog.Trigger>
      <Dialog.Content>
        <input aria-label="Note" />
      </Dialog.Content>
    </Dialog>
  );
}

function NotesFromAButton() {
  const [isOpen, setIsOpen] = useState(false);
  return (
    <>
      <button onClick={() => setIsOpen(true)}>Edit notes</button>
      <Dialog title="Notes" controlled={{ isOpen, set: setIsOpen }}>
        <Dialog.Content>
          <input aria-label="Note" />
        </Dialog.Content>
      </Dialog>
    </>
  );
}

// Opened again from outside while focus is still on its Done button, as a
// parent that reopens it would
function NotesClosedFromInside() {
  const [isOpen, setIsOpen] = useState(false);
  useEffect(() => {
    function reopen() {
      setIsOpen(true);
    }
    document.addEventListener("reopen-notes", reopen);
    return () => document.removeEventListener("reopen-notes", reopen);
  }, []);
  return (
    <>
      <button onClick={() => setIsOpen(true)}>Edit notes</button>
      <Dialog title="Notes" controlled={{ isOpen, set: setIsOpen }}>
        <Dialog.Content>
          <button onClick={() => setIsOpen(false)}>Done</button>
        </Dialog.Content>
      </Dialog>
    </>
  );
}

function NotesThatFocusSearchOnClose() {
  const [isOpen, setIsOpen] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);
  return (
    <>
      <input aria-label="Search notes" ref={searchRef} />
      <button onClick={() => setIsOpen(true)}>Edit notes</button>
      <Dialog
        title="Notes"
        controlled={{ isOpen, set: setIsOpen }}
        // Once the dialog has let go of focus, as useDeleteAccountFlowOpener
        // gives it back to its own button
        onClose={() => setTimeout(() => searchRef.current?.focus())}
      >
        <Dialog.Content>
          <input aria-label="Note" />
        </Dialog.Content>
      </Dialog>
    </>
  );
}

function RenameWithAutoFocus() {
  const [isOpen, setIsOpen] = useState(false);
  return (
    <>
      <button onClick={() => setIsOpen(true)}>Rename</button>
      <Dialog title="Rename" controlled={{ isOpen, set: setIsOpen }}>
        <Dialog.Content>
          <input aria-label="Name" autoFocus />
        </Dialog.Content>
      </Dialog>
    </>
  );
}

interface MenuProps extends Props {
  keepsMenuOpen?: boolean;
}

function NotesFromAMenu({ autoFocus, keepsMenuOpen }: MenuProps) {
  const [isOpen, setIsOpen] = useState(false);
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button aria-label="More actions">…</button>
        </DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuItem
            onSelect={(event) => {
              // As FileActionsMenu does, to keep the menu open under it
              if (keepsMenuOpen) event.preventDefault();
              setIsOpen(true);
            }}
          >
            Edit notes
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <Dialog
        title="Notes"
        autoFocus={autoFocus}
        controlled={{ isOpen, set: setIsOpen }}
      >
        <Dialog.Content>
          <input aria-label="Note" />
        </Dialog.Content>
      </Dialog>
    </>
  );
}

async function openWithTheKeyboard(name: string) {
  const user = userEvent.setup();
  await user.tab();
  await user.keyboard("{Enter}");
  const dialog = await screen.findByRole("dialog", { name });
  await waitFor(() =>
    expect(dialog.contains(document.activeElement)).toBe(true),
  );
  return { user, dialog };
}

async function openFromTheMenu(name: string) {
  const user = userEvent.setup();
  await user.tab();
  await user.keyboard("{Enter}");
  await screen.findByRole("menuitem", { name: "Edit notes" });
  await user.keyboard("{Enter}");
  const dialog = await screen.findByRole("dialog", { name });
  await waitFor(() =>
    expect(dialog.contains(document.activeElement)).toBe(true),
  );
  return { user, dialog };
}

// Radix gives focus back on the task after the dialog's content has gone. A
// drawer's content waits for its closing slide, which happy-dom never runs,
// so end it as a browser would.
async function waitUntilClosed(name: string) {
  const drawer = document.querySelector<HTMLElement>("[data-vaul-drawer]");
  if (drawer) {
    await waitFor(() =>
      expect(drawer.getAttribute("data-state")).toBe("closed"),
    );
    const { animationName } = getComputedStyle(drawer);
    act(() => {
      drawer.dispatchEvent(
        new AnimationEvent("animationend", { animationName }),
      );
    });
  }
  await waitFor(() =>
    expect(screen.queryByRole("dialog", { name, hidden: true })).toBeNull(),
  );
  await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
}

function getButton(name: string) {
  return screen.getByRole("button", { name });
}

describe("a dialog gives focus back to what opened it as it closes", () => {
  test.each(forms)(
    "%s opened from its button with the keyboard gives focus back to the button on Escape",
    async (_, width) => {
      setWindowWidth(width);
      render(<TriggeredNotes autoFocus />);
      const { user } = await openWithTheKeyboard("Notes");

      await user.keyboard("{Escape}");
      await waitUntilClosed("Notes");

      expect(document.activeElement).toBe(getButton("Open notes"));
    },
  );

  test("one opened from another button gives focus back to that button when its close button closes it", async () => {
    setWindowWidth(MODAL_WIDTH);
    render(<NotesFromAButton />);
    const { user, dialog } = await openWithTheKeyboard("Notes");

    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    await waitUntilClosed("Notes");

    expect(document.activeElement).toBe(getButton("Edit notes"));
  });

  test.each(forms)(
    "%s whose field takes focus as it opens gives focus back to the button that opened it",
    async (_, width) => {
      setWindowWidth(width);
      render(<RenameWithAutoFocus />);
      const { user } = await openWithTheKeyboard("Rename");
      expect(document.activeElement).toBe(screen.getByLabelText("Name"));

      await user.keyboard("{Escape}");
      await waitUntilClosed("Rename");

      expect(document.activeElement).toBe(getButton("Rename"));
    },
  );

  test.each(forms)(
    "%s opened from a menu item gives focus back to the menu's button",
    async (_, width) => {
      setWindowWidth(width);
      render(<NotesFromAMenu autoFocus />);
      const { user } = await openFromTheMenu("Notes");

      await user.keyboard("{Escape}");
      await waitUntilClosed("Notes");

      expect(document.activeElement).toBe(getButton("More actions"));
    },
  );

  test("one opened from a menu that stays open gives focus back to the menu item", async () => {
    setWindowWidth(MODAL_WIDTH);
    render(<NotesFromAMenu keepsMenuOpen />);
    const { user } = await openFromTheMenu("Notes");

    await user.keyboard("{Escape}");
    await waitUntilClosed("Notes");

    expect(document.activeElement).toBe(
      screen.getByRole("menuitem", { name: "Edit notes" }),
    );
  });

  test("a drawer opened again before it has finished closing still gives focus back to the button that first opened it", async () => {
    setWindowWidth(DRAWER_WIDTH);
    render(<NotesClosedFromInside />);
    const user = userEvent.setup();
    await user.tab();
    await user.keyboard("{Enter}");
    const dialog = await screen.findByRole("dialog", { name: "Notes" });
    const done = within(dialog).getByRole("button", { name: "Done" });
    const drawer = document.querySelector<HTMLElement>("[data-vaul-drawer]");

    await user.click(done);
    await waitFor(() =>
      expect(drawer?.getAttribute("data-state")).toBe("closed"),
    );
    expect(document.activeElement).toBe(done);
    act(() => {
      document.dispatchEvent(new Event("reopen-notes"));
    });
    await waitFor(() =>
      expect(drawer?.getAttribute("data-state")).toBe("open"),
    );

    await user.click(done);
    await waitUntilClosed("Notes");

    expect(document.activeElement).toBe(getButton("Edit notes"));
  });

  test("focus that its onClose moves elsewhere stays there", async () => {
    setWindowWidth(MODAL_WIDTH);
    render(<NotesThatFocusSearchOnClose />);
    const user = userEvent.setup();
    await user.click(getButton("Edit notes"));
    await screen.findByRole("dialog", { name: "Notes" });

    await user.keyboard("{Escape}");
    await waitUntilClosed("Notes");

    expect(document.activeElement).toBe(screen.getByLabelText("Search notes"));
  });
});
