import { useEffect, useRef } from "react";
import { useShallow } from "zustand/react/shallow";
import { usePersistedPanelWidth } from "@/components/layout/RightPanel/usePersistedPanelWidth";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";
import type { Key } from "@/services/storage/local-storage";
import {
  BUILDER_CANVAS_MIN_WIDTH,
  type BuilderDockPanel,
  otherDockPanel,
  useBuilderDockStore,
  withDockPanel,
} from "../../stores/builderDockStore";
import { fitDockPanels } from "./helpers";

interface Args {
  panel: BuilderDockPanel;
  open: boolean;
  storageKey: Key;
  defaultWidth: number;
  minWidth: number;
  maxWidth: number;
  onClose: () => void;
}

export function useBuilderDock({
  panel,
  open,
  storageKey,
  defaultWidth,
  minWidth,
  maxWidth,
  onClose,
}: Args) {
  const { width: preferredWidth, setWidth } = usePersistedPanelWidth({
    storageKey,
    defaultWidth,
    minWidth,
    maxWidth,
  });
  // Below the large breakpoint the panels float as cards over the canvas, so
  // they take nothing from the row.
  const isDocked = isLargeScreen(useBreakpoint());
  const other = otherDockPanel(panel);
  const self = { open: open && isDocked, width: preferredWidth, minWidth };
  const setPanel = useBuilderDockStore((s) => s.setPanel);

  // Read with this panel's current state merged in, so the frame it opens
  // in already has its fitted width rather than last render's.
  const layout = useBuilderDockStore(
    useShallow((s) => {
      const fitted = fitDockPanels(withDockPanel(s, panel, self));
      return {
        width: fitted.widths[panel],
        otherWidth: s.panels[other].open ? fitted.widths[other] : 0,
        mustClose: fitted.closed === panel,
      };
    }),
  );

  useEffect(() => {
    setPanel(panel, {
      open: open && isDocked,
      width: preferredWidth,
      minWidth,
    });
  }, [panel, open, isDocked, preferredWidth, minWidth, setPanel]);

  useEffect(
    () => () => setPanel(panel, { open: false, width: 0, minWidth: 0 }),
    [panel, setPanel],
  );

  const onCloseRef = useRef(onClose);
  useEffect(() => {
    onCloseRef.current = onClose;
  });
  useEffect(() => {
    if (layout.mustClose) onCloseRef.current();
  }, [layout.mustClose]);

  return {
    width: layout.width,
    setWidth,
    reservedWidth: BUILDER_CANVAS_MIN_WIDTH + layout.otherWidth,
  };
}
