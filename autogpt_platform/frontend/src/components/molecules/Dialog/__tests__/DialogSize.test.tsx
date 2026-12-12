import { describe, expect, test, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { Dialog } from "../Dialog";
import { DialogSize } from "../useDialogCtx";
import { modalSizes } from "../components/styles";

const screenSize = vi.hoisted(() => ({ large: true }));

vi.mock("@/lib/hooks/useBreakpoint", () => ({
  useBreakpoint: () => (screenSize.large ? "lg" : "sm"),
  isLargeScreen: () => screenSize.large,
}));

const SIZES = Object.keys(modalSizes) as DialogSize[];

function renderDialog(size?: DialogSize) {
  render(
    <Dialog
      title="Sized"
      size={size}
      controlled={{ isOpen: true, set: vi.fn() }}
    >
      <Dialog.Content>
        <p>Body</p>
      </Dialog.Content>
    </Dialog>,
  );
  return screen.getByRole("dialog");
}

describe("Dialog size", () => {
  test.each(SIZES)("%s caps the modal with its own max-width", (size) => {
    screenSize.large = true;
    const popup = renderDialog(size);

    expect(popup.className.split(" ")).toContain(modalSizes[size]);
    expect(popup.className).not.toContain("max-w-[60vw]");
    expect(popup.className).toContain("min-w-[40vw]");
  });

  test("without a size the modal keeps its default width", () => {
    screenSize.large = true;
    const popup = renderDialog();

    expect(popup.className).toContain("max-w-[60vw]");
    expect(popup.className).toContain("min-w-[40vw]");
    for (const sizeClass of Object.values(modalSizes))
      expect(popup.className.split(" ")).not.toContain(sizeClass);
    expect(popup.style.maxWidth).toBe("");
  });

  test("keeps the styling a call site still passes beside a size", () => {
    screenSize.large = true;
    render(
      <Dialog
        title="Sized"
        size="sm"
        styling={{ minWidth: "auto" }}
        controlled={{ isOpen: true, set: vi.fn() }}
      >
        <Dialog.Content>
          <p>Body</p>
        </Dialog.Content>
      </Dialog>,
    );
    const popup = screen.getByRole("dialog");

    expect(popup.className.split(" ")).toContain(modalSizes.sm);
    expect(popup.style.minWidth).toBe("auto");
  });

  test.each(SIZES)("%s leaves the drawer below lg full width", (size) => {
    screenSize.large = false;
    const drawer = renderDialog(size);

    expect(drawer.getAttribute("data-slot")).toBe("drawer-popup");
    for (const sizeClass of Object.values(modalSizes))
      expect(drawer.className.split(" ")).not.toContain(sizeClass);
  });
});
