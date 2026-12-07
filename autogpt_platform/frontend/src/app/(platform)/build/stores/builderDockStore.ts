import { create } from "zustand";

export type BuilderDockPanel = "chat" | "blockMenu";

// The narrowest the flow canvas gets beside the docked panels.
export const BUILDER_CANVAS_MIN_WIDTH = 480;

export interface DockPanelState {
  open: boolean;
  /** The width the person chose (stored), before it is fitted to the row. */
  width: number;
  minWidth: number;
}

export interface BuilderDockState {
  /** The width of the row the canvas and both panels share; null until measured. */
  rowWidth: number | null;
  panels: Record<BuilderDockPanel, DockPanelState>;
  /** The panel opened last: it keeps its width, the other one gives way. */
  priority: BuilderDockPanel | null;
}

interface BuilderDockStore extends BuilderDockState {
  setRowWidth: (width: number | null) => void;
  setPanel: (panel: BuilderDockPanel, next: DockPanelState) => void;
}

const CLOSED_PANEL: DockPanelState = { open: false, width: 0, minWidth: 0 };

export function otherDockPanel(panel: BuilderDockPanel): BuilderDockPanel {
  return panel === "chat" ? "blockMenu" : "chat";
}

// The dock with one panel's state replaced; opening a panel gives it priority.
export function withDockPanel(
  state: BuilderDockState,
  panel: BuilderDockPanel,
  next: DockPanelState,
): BuilderDockState {
  const prev = state.panels[panel];
  if (
    prev.open === next.open &&
    prev.width === next.width &&
    prev.minWidth === next.minWidth
  ) {
    return state;
  }
  return {
    rowWidth: state.rowWidth,
    panels: { ...state.panels, [panel]: next },
    priority: next.open && !prev.open ? panel : state.priority,
  };
}

// Lets the builder's two docked panels leave room for each other and for the
// canvas between them (see fitDockPanels).
export const useBuilderDockStore = create<BuilderDockStore>((set) => ({
  rowWidth: null,
  panels: { chat: CLOSED_PANEL, blockMenu: CLOSED_PANEL },
  priority: null,
  setRowWidth: (rowWidth) =>
    set((state) => (state.rowWidth === rowWidth ? state : { rowWidth })),
  setPanel: (panel, next) =>
    set((state) => {
      const updated = withDockPanel(state, panel, next);
      return updated === state ? state : updated;
    }),
}));
