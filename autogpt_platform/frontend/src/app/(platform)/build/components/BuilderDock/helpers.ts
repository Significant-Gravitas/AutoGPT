import {
  BUILDER_CANVAS_MIN_WIDTH,
  type BuilderDockPanel,
  type BuilderDockState,
  type DockPanelState,
  otherDockPanel,
} from "../../stores/builderDockStore";

interface DockLayout {
  /** The width each panel renders at. */
  widths: Record<BuilderDockPanel, number>;
  /** A panel that has to close so the other one fits, or null. */
  closed: BuilderDockPanel | null;
}

function fitAlone(width: number, minWidth: number, room: number) {
  return Math.max(minWidth, Math.min(width, room));
}

function fitIfOpen(panel: DockPanelState, room: number) {
  return panel.open ? fitAlone(panel.width, panel.minWidth, room) : panel.width;
}

// Fits the open panels into the row so the canvas keeps
// BUILDER_CANVAS_MIN_WIDTH. The panel opened last keeps its width when it
// can: the other one shrinks first, down to its minimum; then the one opened
// last does; and when both at their minimum still do not fit, the other one
// closes. The widths people chose are left alone, so a panel grows back once
// there is room again.
export function fitDockPanels(state: BuilderDockState): DockLayout {
  const { rowWidth, panels } = state;
  const widths = { chat: panels.chat.width, blockMenu: panels.blockMenu.width };
  if (!rowWidth) return { widths, closed: null };

  const room = rowWidth - BUILDER_CANVAS_MIN_WIDTH;
  const first: BuilderDockPanel =
    state.priority ?? (panels.blockMenu.open ? "blockMenu" : "chat");
  const second = otherDockPanel(first);
  const a = panels[first];
  const b = panels[second];

  if (!a.open || !b.open) {
    return {
      widths: {
        chat: fitIfOpen(panels.chat, room),
        blockMenu: fitIfOpen(panels.blockMenu, room),
      },
      closed: null,
    };
  }

  const secondWidth = Math.max(b.minWidth, Math.min(b.width, room - a.width));
  const firstWidth = Math.max(
    a.minWidth,
    Math.min(a.width, room - secondWidth),
  );
  if (firstWidth + secondWidth <= room) {
    return {
      widths: { ...widths, [first]: firstWidth, [second]: secondWidth },
      closed: null,
    };
  }
  return {
    widths: { ...widths, [first]: fitAlone(a.width, a.minWidth, room) },
    closed: second,
  };
}
