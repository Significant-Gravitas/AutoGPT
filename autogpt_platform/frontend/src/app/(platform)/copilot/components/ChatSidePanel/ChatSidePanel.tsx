"use client";

import { ArrowUpRight01Icon, Cancel01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { RightPanel } from "@/components/layout/RightPanel/RightPanel";
import { cn } from "@/lib/utils";
import { PANEL_RESERVED_WIDTH } from "../../store";
import { ComputerFace } from "./components/ComputerFace/ComputerFace";
import { useArtifactFullscreen } from "../ArtifactPanel/useArtifactFullscreen";
import { ArtifactsTab } from "../ContextPanel/components/ArtifactsTab/ArtifactsTab";
import { IntegrationsTab } from "../ContextPanel/components/IntegrationsTab/IntegrationsTab";
import { WorkspaceFileCards } from "../WorkspaceFileCards/WorkspaceFileCards";
import { ActivityTab } from "./components/ActivityTab";
import { ProfileFace } from "./components/ProfileFace/ProfileFace";
import { FilePreviewFace } from "./components/FilePreviewFace";
import { SidePanelTabs } from "./components/SidePanelTabs";
import { useChatSidePanel } from "./useChatSidePanel";

interface Props {
  sessionId: string;
}

/** The chat's one side panel: its files (a file opens in place), what it set
 *  running, its expert's tools and its computer, behind one row of tabs. */
export function ChatSidePanel({ sessionId }: Props) {
  const {
    isOpen,
    face,
    expert,
    isComputerAvailable,
    selectFace,
    close,
    width,
    onWidthChange,
    minWidth,
    maxWidth,
  } = useChatSidePanel();
  const {
    fullscreenRef,
    isFullscreen,
    canFullscreen,
    toggleFullscreen,
    exitFullscreen,
  } = useArtifactFullscreen();
  const canExpand =
    // The computer has its own large view, opened from its card.
    canFullscreen && face === "preview";
  const isList =
    face === "files" ||
    face === "activity" ||
    face === "integrations" ||
    face === "profile";

  function runAfterFullscreenExit(action: () => void) {
    if (document.fullscreenElement !== fullscreenRef.current) {
      action();
      return;
    }
    void exitFullscreen().then((didExit) => {
      if (didExit) action();
    });
  }

  return (
    <RightPanel
      data-chat-side-panel
      open={isOpen}
      width={width}
      onWidthChange={onWidthChange}
      minWidth={minWidth}
      maxWidth={maxWidth}
      reservedWidth={PANEL_RESERVED_WIDTH}
      fitToRow
      contentRef={fullscreenRef}
      isFullscreen={isFullscreen}
    >
      {face !== "profile" && (
        <SidePanelTabs
          face={face}
          showTools={!!expert}
          showComputer={isComputerAvailable}
          onSelect={(value) => runAfterFullscreenExit(() => selectFace(value))}
          onClose={() => runAfterFullscreenExit(close)}
          isFullscreen={isFullscreen}
          onToggleFullscreen={canExpand ? toggleFullscreen : undefined}
        />
      )}
      {face === "preview" && <FilePreviewFace />}
      {face === "computer" && (
        <div className="flex min-h-0 flex-1 flex-col">
          <ComputerFace sessionId={sessionId} expert={expert} />
        </div>
      )}
      {face === "artifacts" && <ArtifactsTab sessionId={sessionId} />}
      {isList && (
        <div
          data-panel-scroll
          className={cn(
            "relative min-h-0 flex-1 overflow-x-hidden overflow-y-auto p-3",
            face === "profile" ? "pt-0" : "pt-4",
          )}
        >
          {face === "files" && (
            <WorkspaceFileCards
              sessionId={sessionId}
              expert={expert}
              showActivity={false}
            />
          )}
          {face === "activity" && <ActivityTab sessionId={sessionId} />}
          {face === "integrations" && <IntegrationsTab />}
          {face === "profile" && (
            <>
              {/* In the scrolling content, over the badge's corner: the
                  strap still hangs from the top edge, and the buttons
                  leave with the badge instead of covering what scrolls. */}
              <div className="absolute top-2 right-2 z-raised flex items-center gap-0.5">
                <Button
                  as="NextLink"
                  href={expert ? `/team/${expert.id}` : "/team/autopilot"}
                  variant="ghost"
                  size="icon-bar"
                  shape="soft"
                  leadingIcon={ArrowUpRight01Icon}
                  aria-label="Open full profile"
                />
                <Button
                  variant="ghost"
                  size="icon-bar"
                  shape="soft"
                  leadingIcon={Cancel01Icon}
                  onClick={close}
                  aria-label="Close profile"
                />
              </div>
              <ProfileFace expert={expert} />
            </>
          )}
        </div>
      )}
    </RightPanel>
  );
}
