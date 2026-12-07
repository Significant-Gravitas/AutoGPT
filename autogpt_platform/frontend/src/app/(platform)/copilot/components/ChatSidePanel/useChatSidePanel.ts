"use client";

import { useEffect, useState } from "react";
import { useGetV2GetSessionComputer } from "@/app/api/__generated__/endpoints/chat/chat";
import { okData } from "@/app/api/helpers";
import { capturePostHogEvent } from "@/services/analytics/posthog-capture";
import { ChatPanelEvent } from "@/services/analytics/posthog-events";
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

export function useChatSidePanel(sessionId: string) {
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
    // Tools and the old artifacts list no longer have a tab of their own.
    if (activeTab === "integrations" || activeTab === "artifacts")
      return "files";
    return activeTab;
  }

  // Closing clears the preview and the computer at once; holding the last
  // face keeps the content still while the panel slides shut.
  const liveFace = getLiveFace();
  const [heldFace, setHeldFace] = useState(liveFace);
  if (isOpen && heldFace !== liveFace) setHeldFace(liveFace);
  const face = isOpen ? liveFace : heldFace;

  // Once the user has looked at the computer in this chat, its tab stays in
  // the row until the chat changes, running or not.
  const [computerSeenIn, setComputerSeenIn] = useState<string | null>(null);
  if (isOpen && face === "computer" && computerSeenIn !== sessionId)
    setComputerSeenIn(sessionId);

  // The Computer tab is there once this chat has a computer running, or
  // once the user has opened it; a chat that never used one has no tab.
  const { data: isComputerRunning = false } = useGetV2GetSessionComputer(
    sessionId,
    {
      query: {
        enabled: isOpen && isComputerAvailable,
        select: (res) => okData(res)?.box?.state === "running",
      },
    },
  );
  const showComputerTab =
    isComputerAvailable &&
    (face === "computer" ||
      computerSeenIn === sessionId ||
      artifactPanel.computer !== null ||
      isComputerRunning);

  // A file opened from Activity belongs to Activity: its tab stays lit and
  // Back returns there. Anywhere else it belongs to Files.
  const previewTab: "files" | "activity" =
    activeTab === "activity" ? "activity" : "files";

  // Which face people actually look at, so the panel's tabs can be judged on
  // use rather than on guesses.
  useEffect(() => {
    if (isOpen) capturePostHogEvent(ChatPanelEvent.FACE_SHOWN, { face });
  }, [isOpen, face]);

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
    showComputerTab,
    previewTab,
    selectFace,
    close,
    width: isWide ? artifactPanelWidth : contextPanelWidth,
    onWidthChange: isWide ? setArtifactPanelWidth : setContextPanelWidth,
    minWidth: isWide ? MIN_ARTIFACT_PANEL_WIDTH : MIN_CONTEXT_PANEL_WIDTH,
    maxWidth: isWide ? undefined : MAX_CONTEXT_PANEL_WIDTH,
  };
}
