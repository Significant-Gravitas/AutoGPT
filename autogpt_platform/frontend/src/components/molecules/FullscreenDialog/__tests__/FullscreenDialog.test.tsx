import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { expect, test } from "vitest";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { FullscreenDialog } from "../FullscreenDialog";

function Harness({ autoFocus = false }: { autoFocus?: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <button onClick={() => setOpen(true)}>Edit Soul</button>
      <button>Background action</button>
      {open ? (
        <FullscreenDialog title="Maria's Soul" onClose={() => setOpen(false)}>
          <button onClick={() => setOpen(false)}>Close Soul</button>
          <input aria-label="Identity" autoFocus={autoFocus} />
          <button>Save Soul</button>
        </FullscreenDialog>
      ) : null}
    </div>
  );
}

function MenuHarness() {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button>More actions</button>
        </DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuItem onSelect={() => setOpen(true)}>
            Edit Soul
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      {open ? (
        <FullscreenDialog title="Maria's Soul" onClose={() => setOpen(false)}>
          <input aria-label="Identity" autoFocus />
        </FullscreenDialog>
      ) : null}
    </div>
  );
}

test("focuses and traps the mobile panel, hides the background, and restores focus", async () => {
  render(<Harness />);
  const trigger = screen.getByRole("button", { name: "Edit Soul" });
  await userEvent.click(trigger);
  const dialog = await screen.findByRole("dialog", { name: "Maria's Soul" });
  await waitFor(() =>
    expect(dialog.contains(document.activeElement)).toBe(true),
  );
  expect(
    screen.queryByRole("button", { name: "Background action" }),
  ).toBeNull();
  const first = screen.getByRole("button", { name: "Close Soul" });
  const last = screen.getByRole("button", { name: "Save Soul" });
  last.focus();
  await userEvent.tab();
  expect(document.activeElement).toBe(first);
  await userEvent.tab({ shift: true });
  expect(document.activeElement).toBe(last);
  await userEvent.keyboard("{Escape}");
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  await waitFor(() => expect(document.activeElement).toBe(trigger));
});

test("restores focus to the opener when content has an autoFocus field", async () => {
  render(<Harness autoFocus />);
  const trigger = screen.getByRole("button", { name: "Edit Soul" });
  await userEvent.click(trigger);
  await screen.findByRole("dialog", { name: "Maria's Soul" });
  const input = screen.getByLabelText("Identity");
  await waitFor(() => expect(document.activeElement).toBe(input));
  await userEvent.keyboard("{Escape}");
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  await waitFor(() => expect(document.activeElement).toBe(trigger));
});

test("opened from a menu item returns focus to the menu button", async () => {
  render(<MenuHarness />);
  const menuButton = screen.getByRole("button", { name: "More actions" });
  await userEvent.click(menuButton);
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Edit Soul" }),
  );
  await screen.findByRole("dialog", { name: "Maria's Soul" });
  const input = screen.getByLabelText("Identity");
  await waitFor(() => expect(document.activeElement).toBe(input));
  await userEvent.keyboard("{Escape}");
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  await waitFor(() => expect(document.activeElement).toBe(menuButton));
});
