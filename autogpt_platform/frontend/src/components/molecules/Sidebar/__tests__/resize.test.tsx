import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import type { CSSProperties } from "react";
import { beforeEach, describe, expect, it } from "vitest";

import {
  Sidebar,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarRail,
} from "../Sidebar";
import {
  parseSidebarWidthCookie,
  SIDEBAR_WIDTH_COOKIE_NAME,
} from "../sidebar-cookie";

// The shell's widths in pixels, as the token file gives them at 16px.
const TOKENS = {
  "--shell-sidebar-width-collapsed": "48px",
  "--shell-sidebar-width-min": "160px",
  "--shell-sidebar-width-labels": "224px",
  "--shell-sidebar-width-max": "416px",
  "--sidebar-width": "292px",
} as CSSProperties;

interface Options {
  resizable?: boolean;
  defaultOpen?: boolean;
  defaultWidth?: number;
  side?: "left" | "right";
}

function load({
  resizable = true,
  defaultOpen,
  defaultWidth,
  side,
}: Options = {}) {
  return render(
    <SidebarProvider
      resizable={resizable}
      defaultOpen={defaultOpen}
      defaultWidth={defaultWidth}
      style={TOKENS}
    >
      <Sidebar collapsible="icon" side={side}>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton>
              <span>Home</span>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
        <SidebarRail />
      </Sidebar>
    </SidebarProvider>,
  );
}

function wrapper() {
  const element = document.querySelector<HTMLElement>(
    "[data-slot=sidebar-wrapper]",
  );
  if (!element) throw new Error("no sidebar wrapper");
  return element;
}

function sidebarWidth() {
  return wrapper().style.getPropertyValue("--sidebar-width");
}

function labelOpacity() {
  return wrapper().style.getPropertyValue("--sidebar-label-opacity");
}

function sidebarState() {
  return document
    .querySelector("[data-collapsible]")
    ?.getAttribute("data-state");
}

function widthCookie() {
  return parseSidebarWidthCookie(
    document.cookie
      .split("; ")
      .find((cookie) => cookie.startsWith(`${SIDEBAR_WIDTH_COOKIE_NAME}=`))
      ?.slice(SIDEBAR_WIDTH_COOKIE_NAME.length + 1),
  );
}

function handle() {
  return screen.getByRole("separator", { name: "Resize sidebar" });
}

function dragTo(from: number, ...stops: number[]) {
  fireEvent.pointerDown(handle(), { button: 0, clientX: from, pointerId: 1 });
  for (const clientX of stops) {
    fireEvent.pointerMove(handle(), { clientX, pointerId: 1 });
  }
}

function release(at: number) {
  fireEvent.pointerUp(handle(), { clientX: at, pointerId: 1 });
}

beforeEach(() => {
  document.cookie = `${SIDEBAR_WIDTH_COOKIE_NAME}=; path=/; max-age=0`;
});

describe("a resizable sidebar", () => {
  it("follows the drag and keeps the width it is released at", () => {
    load();

    dragTo(292, 340);
    expect(sidebarWidth()).toBe("340px");
    expect(wrapper().getAttribute("data-resizing")).toBe("true");

    release(340);

    expect(wrapper().getAttribute("data-resizing")).toBe("false");
    expect(sidebarWidth()).toContain("340px");
    expect(sidebarState()).toBe("expanded");
    expect(widthCookie()).toBe(340);
  });

  it("fades the labels as it narrows, and brings them back when dragged wider", () => {
    load();

    dragTo(292, 192);
    expect(labelOpacity()).toBe("0.5");

    fireEvent.pointerMove(handle(), { clientX: 120, pointerId: 1 });
    expect(labelOpacity()).toBe("0");
    expect(sidebarWidth()).toBe("120px");

    fireEvent.pointerMove(handle(), { clientX: 260, pointerId: 1 });
    expect(labelOpacity()).toBe("1");

    release(260);
  });

  it("settles to the icon rail when released under the snap width", () => {
    load();

    dragTo(292, 120);
    // Already the rail's layout, at the dragged width.
    expect(sidebarState()).toBe("collapsed");
    expect(wrapper().style.getPropertyValue("--sidebar-width-icon")).toBe(
      "120px",
    );
    release(120);

    expect(wrapper().style.getPropertyValue("--sidebar-width-icon")).toBe(
      "var(--shell-sidebar-width-collapsed)",
    );

    expect(sidebarState()).toBe("collapsed");
    expect(labelOpacity()).toBe("1");
    expect(widthCookie()).toBeUndefined();
  });

  it("opens from the rail once dragged past the snap width", () => {
    load({ defaultOpen: false });

    dragTo(48, 100);
    expect(sidebarState()).toBe("collapsed");

    fireEvent.pointerMove(handle(), { clientX: 240, pointerId: 1 });
    expect(sidebarState()).toBe("expanded");
    release(240);

    expect(sidebarWidth()).toContain("240px");
  });

  it("stays collapsed when a drag out of the rail is cancelled", () => {
    load({ defaultOpen: false });

    dragTo(48, 240);
    expect(sidebarState()).toBe("expanded");
    fireEvent.pointerCancel(handle(), { pointerId: 1 });

    expect(sidebarState()).toBe("collapsed");
    expect(widthCookie()).toBeUndefined();
  });

  it("widens a sidebar on the right when its edge is dragged left", () => {
    load({ side: "right" });

    dragTo(800, 760);
    release(760);

    expect(widthCookie()).toBe(332);
  });

  it("never goes wider than the widest width", () => {
    load();

    dragTo(292, 900);
    release(900);

    expect(widthCookie()).toBe(416);
  });

  it("toggles on a press that does not move", () => {
    load();

    dragTo(292);
    release(292);

    expect(sidebarState()).toBe("collapsed");
  });

  it("resizes with the arrow keys and collapses below the snap width", () => {
    load({ defaultWidth: 170 });

    fireEvent.keyDown(handle(), { key: "ArrowRight" });
    expect(widthCookie()).toBe(186);

    fireEvent.keyDown(handle(), { key: "ArrowLeft" });
    fireEvent.keyDown(handle(), { key: "ArrowLeft" });
    fireEvent.keyDown(handle(), { key: "ArrowLeft" });
    expect(sidebarState()).toBe("collapsed");

    fireEvent.keyDown(handle(), { key: "ArrowRight" });
    expect(sidebarState()).toBe("expanded");
  });

  it("starts at the remembered width, held between the narrowest and widest", () => {
    load({ defaultWidth: 333 });

    expect(sidebarWidth()).toBe(
      "clamp(var(--shell-sidebar-width-min), 333px, var(--shell-sidebar-width-max))",
    );
    expect(handle().getAttribute("aria-valuenow")).toBe("333");
  });
});

describe("a sidebar that is not resizable", () => {
  it("keeps the rail as a toggle and its own width", () => {
    load({ resizable: false });

    expect(screen.queryByRole("separator")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Toggle Sidebar" }));

    expect(sidebarState()).toBe("collapsed");
    expect(sidebarWidth()).toBe("292px");
  });
});

describe("the sidebar width cookie", () => {
  it("reads a whole pixel count and nothing else", () => {
    expect(parseSidebarWidthCookie("320")).toBe(320);
    expect(parseSidebarWidthCookie("320px")).toBeUndefined();
    expect(parseSidebarWidthCookie("1e9")).toBeUndefined();
    expect(parseSidebarWidthCookie(undefined)).toBeUndefined();
  });
});
