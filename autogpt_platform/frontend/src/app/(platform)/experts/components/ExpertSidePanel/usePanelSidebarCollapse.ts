import {
  getPersistedSidebarOpen,
  useOptionalSidebar,
} from "@/components/molecules/Sidebar/Sidebar";
import { useEffect, useLayoutEffect, useRef } from "react";

// For all panels together: one can take another's place in the same step, and the
// second would find the sidebar the way the first has folded it.
let openPanels = 0;
let wasOpenBefore = false;
let isChangingPanel = false;

export function usePanelSidebarCollapse(isPanelOpen: boolean) {
  const sidebar = useOptionalSidebar();
  const sidebarRef = useRef(sidebar);
  useLayoutEffect(() => {
    sidebarRef.current = sidebar;
  }, [sidebar]);
  const hasSidebar = Boolean(sidebar);

  useEffect(() => {
    const current = sidebarRef.current;
    if (!isPanelOpen || !current) return;
    const isFirst = openPanels === 0 && !isChangingPanel;
    if (isFirst) wasOpenBefore = current.open;
    openPanels += 1;
    // Open beside a panel that has folded it, it was opened by hand.
    if (isFirst || !current.open) current.setOpen(false, { persist: false });
    current.setOpenMobile(false);

    return () => {
      openPanels -= 1;
      if (openPanels > 0) return;
      isChangingPanel = true;
      queueMicrotask(() => (isChangingPanel = false));
      const latest = sidebarRef.current;
      // A toggle made while the panel was up is remembered, and wins.
      if (wasOpenBefore && latest && !latest.open)
        latest.setOpen(getPersistedSidebarOpen() ?? true, { persist: false });
    };
  }, [isPanelOpen, hasSidebar]);
}
