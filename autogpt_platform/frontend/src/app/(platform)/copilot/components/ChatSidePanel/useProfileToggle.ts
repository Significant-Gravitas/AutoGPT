"use client";

import { create } from "zustand";
import { useCopilotUIStore } from "../../store";

interface ReturnTarget {
  tab: "files" | "activity";
  /** The computer was showing over that tab. */
  computer: boolean;
}

interface ReturnState {
  /** What the panel showed when the profile opened over it; null when
   *  opening the profile is what opened the panel. */
  target: ReturnTarget | null;
}

// Shared by the header's button and the panel's own close button. A store,
// not a module variable: the React Compiler treats module variables as
// constants and inlines their reads.
const useReturnStore = create<ReturnState>(() => ({ target: null }));

/** The profile opens over whatever the panel shows and, on closing, gives
 *  that back; a panel the profile opened closes with it. */
export function useProfileToggle() {
  const artifactPanel = useCopilotUIStore((s) => s.artifactPanel);
  const isComputerAvailable = useCopilotUIStore((s) => s.isComputerAvailable);
  const showContextPanelTab = useCopilotUIStore((s) => s.showContextPanelTab);
  const openComputer = useCopilotUIStore((s) => s.openComputer);
  const closeArtifactPanel = useCopilotUIStore((s) => s.closeArtifactPanel);
  const markUserClosed = useCopilotUIStore((s) => s.markUserClosedForAutoOpen);

  const { isOpen, activeTab, activeArtifact, isComputerOpen, mode } =
    artifactPanel;
  const isComputerShowing =
    isComputerOpen && mode === "computer" && isComputerAvailable;
  const isProfileOpen =
    isOpen &&
    activeTab === "profile" &&
    activeArtifact == null &&
    !isComputerShowing;

  function openProfile() {
    useReturnStore.setState({
      target: isOpen
        ? {
            tab: activeTab === "activity" ? "activity" : "files",
            computer: isComputerShowing,
          }
        : null,
    });
    showContextPanelTab("profile");
  }

  function closeProfile() {
    const { target } = useReturnStore.getState();
    useReturnStore.setState({ target: null });
    if (!target) {
      markUserClosed();
      closeArtifactPanel();
      return;
    }
    showContextPanelTab(target.tab);
    if (target.computer) openComputer();
  }

  /** Back from the profile to the panel's tabs: the one it was opened over,
   *  or Files when the profile opened the panel itself. */
  function backToTabs() {
    const { target } = useReturnStore.getState();
    useReturnStore.setState({ target: null });
    showContextPanelTab(target?.tab ?? "files");
    if (target?.computer) openComputer();
  }

  function toggleProfile() {
    if (isProfileOpen) closeProfile();
    else openProfile();
  }

  return { isProfileOpen, toggleProfile, closeProfile, backToTabs };
}
