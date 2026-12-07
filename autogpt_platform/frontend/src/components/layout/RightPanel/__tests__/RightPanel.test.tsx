import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RightPanel } from "../RightPanel";

const ROW_WIDTH = 900;
const RESERVED_WIDTH = 440;

interface Options {
  open?: boolean;
  width?: number;
  fitToRow?: boolean;
  variant?: "flat" | "card";
  isFullscreen?: boolean;
}

function renderPanel({ open = true, width = 500, ...rest }: Options = {}) {
  return render(
    <div data-row>
      <RightPanel
        data-testid="panel"
        aria-label="Files"
        open={open}
        width={width}
        onWidthChange={vi.fn()}
        minWidth={280}
        reservedWidth={RESERVED_WIDTH}
        {...rest}
      >
        <p>Panel content</p>
      </RightPanel>
    </div>,
  );
}

function contentWidth() {
  const content = screen.getByText("Panel content").parentElement;
  return content?.style.getPropertyValue("--panel-width");
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("RightPanel", () => {
  it("renders nothing while closed", () => {
    renderPanel({ open: false });

    expect(screen.queryByText("Panel content")).toBeNull();
    expect(screen.queryByRole("separator")).toBeNull();
  });

  it("shows its content at the asked-for width, with a resize handle", async () => {
    renderPanel({ width: 500 });

    const panel = screen.getByTestId("panel");
    await waitFor(() => expect(panel.style.width).toBe("500px"));
    expect(panel.getAttribute("aria-label")).toBe("Files");
    expect(contentWidth()).toBe("500px");
    expect(
      screen.getByRole("separator", { name: "Resize panel" }),
    ).toBeDefined();
  });

  it("renders as an aside when asked to", () => {
    render(
      <RightPanel
        as="aside"
        aria-label="Details"
        open
        width={400}
        onWidthChange={vi.fn()}
        minWidth={280}
      >
        <p>Panel content</p>
      </RightPanel>,
    );

    expect(
      screen.getByRole("complementary", { name: "Details" }),
    ).toBeDefined();
  });

  it("keeps the card's content inside its gutter", () => {
    renderPanel({ width: 500, variant: "card" });

    expect(contentWidth()).toBe("calc(500px - 0.75rem)");
  });

  it("lets fullscreen content stop following the panel's width", () => {
    renderPanel({ width: 500, variant: "card", isFullscreen: true });

    expect(contentWidth()).toBe("100%");
  });

  it("shrinks to the space the row leaves when fitted to it", async () => {
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(
      function (this: HTMLElement) {
        return this.hasAttribute("data-row") ? ROW_WIDTH : 0;
      },
    );
    renderPanel({ width: 640, fitToRow: true });

    const fitted = ROW_WIDTH - RESERVED_WIDTH;
    await waitFor(() => expect(contentWidth()).toBe(`${fitted}px`));
  });

  it("keeps the asked-for width when it is not fitted to the row", async () => {
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(
      function (this: HTMLElement) {
        return this.hasAttribute("data-row") ? ROW_WIDTH : 0;
      },
    );
    renderPanel({ width: 640 });

    const panel = screen.getByTestId("panel");
    await waitFor(() => expect(panel.style.width).toBe("640px"));
    expect(contentWidth()).toBe("640px");
  });
});
