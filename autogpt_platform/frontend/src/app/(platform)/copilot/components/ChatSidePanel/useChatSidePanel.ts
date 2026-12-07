"use client";

import { useState } from "react";
import {
  MAX_CONTEXT_PANEL_WIDTH,
  MIN_ARTIFACT_PANEL_WIDTH,
  MIN_CONTEXT_PANEL_WIDTH,
  type ContextPanelTab,
  useCopilotUIStore,
} from "../../store";

/** What the panel shows: one of its tabs, a file opened from the files tab,
 *  or the chat's computer. */
export type SidePanelFace = ContextPanelTab | "preview" | "computer";

export function useChatSidePanel() {
  const artifactPanel = useCopilotUIStore((s) => s.artifactPanel);
  const contextPanelWidth = useCopilotUIStore((s) => s.contextPanelWidth);
  const artifactPanelWidth = useCopilotUIStore((s) => s.artifactPanelWidth);
  const setContextPanelWidth = useCopilotUIStore((s) => s.setContextPanelWidth);
  const setArtifactPanelWidth = useCopilotUIStore(
    (s) => s.setArtifactPanelWidth,
  );
  const expert = useCopilotUIStore((s) => s.contextPanelExpert);
  const isComputerAvailable = useCopilotUIStore((s) => s.isComputerAvailable);
  const showContextPanelTab = useCopilotUIStore((s) => s.showContextPanelTab);
  const openComputer = useCopilotUIStore((s) => s.openComputer);
  const closeArtifactPanel = useCopilotUIStore((s) => s.closeArtifactPanel);
  const markUserClosed = useCopilotUIStore((s) => s.markUserClosedForAutoOpen);

  const { isOpen, activeArtifact, activeTab, isComputerOpen, mode } =
    artifactPanel;

  function getLiveFace(): SidePanelFace {
    if (isComputerOpen && mode === "computer" && isComputerAvailable)
      return "computer";
    if (activeArtifact) return "preview";
    if (activeTab === "integrations" && !expert) return "files";
    return activeTab;
  }

  // Closing clears the preview and the computer at once; holding the last
  // face keeps the content still while the panel slides shut.
  const liveFace = getLiveFace();
  const [heldFace, setHeldFace] = useState(liveFace);
  if (isOpen && heldFace !== liveFace) setHeldFace(liveFace);
  const face = isOpen ? liveFace : heldFace;

  // A file needs room; a list or the computer's card does not.
  const isWide = face === "preview";

  function selectFace(next: ContextPanelTab | "computer") {
    if (next === "computer") openComputer();
    else showContextPanelTab(next);
  }

  function close() {
    markUserClosed();
    closeArtifactPanel();
  }

  return {
    isOpen,
    face,
    expert,
    isComputerAvailable,
    selectFace,
    close,
    width: isWide ? artifactPanelWidth : contextPanelWidth,
    onWidthChange: isWide ? setArtifactPanelWidth : setContextPanelWidth,
    minWidth: isWide ? MIN_ARTIFACT_PANEL_WIDTH : MIN_CONTEXT_PANEL_WIDTH,
    maxWidth: isWide ? undefined : MAX_CONTEXT_PANEL_WIDTH,
  };
}
