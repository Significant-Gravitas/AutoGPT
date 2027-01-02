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
import { readFileSync } from "node:fs";
import { toast as sonner } from "sonner";
import { afterEach, describe, expect, it, onTestFinished, vi } from "vitest";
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
    ["goes by itself", { duration: 60_000 }],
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
      toast({
        title: "Saved",
        action: <button>Undo</button>,
        duration: Infinity,
      });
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

  it("is reached with Tab wherever it shows, one after the other", async () => {
    await openForm();
    act(() => {
      toast({
        title: "Saved",
        action: <button>Undo</button>,
        duration: Infinity,
      });
      sonner("You're offline", {
        position: "top-center",
        duration: Infinity,
        action: <button>Retry</button>,
      });
    });
    const undo = await screen.findByRole("button", { name: "Undo" });
    const retry = await screen.findByRole("button", { name: "Retry" });
    act(() => screen.getByLabelText("Name").focus());
    const visited = new Set<Element | null>();
    for (let i = 0; i < 12; i += 1) {
      await userEvent.tab();
      visited.add(document.activeElement);
    }
    expect([undo, retry].filter((each) => !visited.has(each))).toEqual([]);
    expect(visited.has(screen.getByLabelText("Name"))).toBe(true);
  });

  it("gives the focus back when it goes with the focus in it", async () => {
    await openForm();
    act(() => {
      toast({ title: "Stays", duration: Infinity });
      toast({
        replaceKey: "saved",
        title: "Saved",
        action: <button>Undo</button>,
        duration: Infinity,
      });
    });
    const undo = await screen.findByRole("button", { name: "Undo" });
    act(() => screen.getByLabelText("Name").focus());
    act(() => undo.focus());
    // Other browsers than Chromium say nothing when a focused element goes.
    const keepQuiet = (event: Event) => event.stopImmediatePropagation();
    window.addEventListener("focusout", keepQuiet, true);
    onTestFinished(() =>
      window.removeEventListener("focusout", keepQuiet, true),
    );
    act(() => void sonner.dismiss("saved"));

    await waitFor(() => expect(screen.queryByText("Saved")).toBeNull());
    expect(screen.getByText("Stays")).toBeDefined();
    await waitFor(() =>
      expect(document.activeElement).toBe(screen.getByLabelText("Name")),
    );
  });
});

it("is reached with Tab over a dialog that isn't one of ours", async () => {
  render(
    <>
      <div role="dialog" aria-modal="true">
        <button>Done</button>
      </div>
      <button>Behind it</button>
      <Toaster />
    </>,
  );
  act(() => {
    toast({
      title: "Saved",
      action: <button>Undo</button>,
      duration: Infinity,
    });
  });
  await screen.findByText("Saved");
  const done = screen.getByRole("button", { name: "Done" });
  act(() => done.focus());
  await userEvent.tab();
  expect(document.activeElement?.closest("[data-sonner-toast]")).not.toBeNull();
  for (let i = 0; i < 4 && document.activeElement !== done; i += 1) {
    await userEvent.tab();
  }
  expect(document.activeElement).toBe(done);
});

// What registers a message with a dialog has to be the dialog's own copy. The
// lockfile names each version once, and then each copy of it: one version is
// there twice when two packages bring different peers.
it.each(["react-dismissable-layer", "react-focus-scope"])(
  "has one copy of @radix-ui/%s installed",
  (name) => {
    const [versions, copies] = readFileSync("pnpm-lock.yaml", "utf8")
      .split("\nsnapshots:\n")
      .map((part) =>
        part.match(new RegExp(`^  '@radix-ui/${name}@.+':$`, "gm")),
      );
    expect(versions).toHaveLength(1);
    expect(copies).toHaveLength(1);
  },
);
