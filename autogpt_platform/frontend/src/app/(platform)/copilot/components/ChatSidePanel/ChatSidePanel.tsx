"use client";

import { motion } from "framer-motion";
import { RightPanel } from "@/components/layout/RightPanel/RightPanel";
import { cn } from "@/lib/utils";
import { PANEL_RESERVED_WIDTH } from "../../store";
import { ComputerFace } from "./components/ComputerFace/ComputerFace";
import { ActivityTab } from "./components/ActivityTab";
import { FilesTab, type FilesView } from "./components/FilesTab";
import { PanelCornerActions } from "./components/PanelCornerActions";
import { usePanelStack } from "./components/PanelStack/usePanelStack";
import { ProfileFace } from "./components/ProfileFace/ProfileFace";
import { FilePreviewFace } from "./components/FilePreviewFace";
import type { ActivityView } from "./components/ActivityTab";
import { SidePanelTabs } from "./components/SidePanelTabs";
import { useChatSidePanel } from "./useChatSidePanel";
import { useExpandInPlace } from "./useExpandInPlace";
import { useProfileToggle } from "./useProfileToggle";

interface Props {
  sessionId: string;
}

/** The chat's one side panel: its files (a file opens in place), what it set
 *  running and, once it has one, its computer, behind one row of tabs. Who
 *  the chat is with opens over them from the header. */
export function ChatSidePanel({ sessionId }: Props) {
  const {
    isOpen,
    face,
    expert,
    showComputerTab,
    previewTab,
    selectFace,
    close,
    width,
    onWidthChange,
    minWidth,
    maxWidth,
  } = useChatSidePanel(sessionId);
  const { backToTabs } = useProfileToggle();
  // An open file can grow over the whole window and back.
  const {
    isExpanded,
    isOpen: isExpandedOpen,
    toggle: toggleExpanded,
    collapse: collapseExpanded,
    reset: resetExpanded,
    viewMotion,
    scrimMotion,
  } = useExpandInPlace();
  if (face !== "preview" && isExpanded) resetExpanded();
  // A run opened from Activity; leaving the tab drops it.
  const activityStack = usePanelStack<ActivityView>();
  if (face !== "activity" && activityStack.current) activityStack.reset();
  // The full list opened from the Files tab. A file opened from it keeps it,
  // so Back from the file lands on the list again.
  const filesStack = usePanelStack<FilesView>();
  if (face !== "files" && face !== "preview" && filesStack.current) {
    filesStack.reset();
  }

  const isList = face === "files" || face === "activity" || face === "profile";
  // A view drilled into from the header or a tab takes the tab row's place,
  // with its back control and the panel's own buttons in one top bar.
  const isActivityDetail = face === "activity" && !!activityStack.current;
  const isFilesDetail = face === "files" && !!filesStack.current;
  // An open file has one bar of its own: its name, what can be done with it
  // and the panel's buttons.
  const hidesTabs =
    face === "profile" ||
    face === "preview" ||
    isActivityDetail ||
    isFilesDetail;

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
    >
      {!hidesTabs && (
        <SidePanelTabs
          face={face}
          previewTab={previewTab}
          showComputer={showComputerTab}
          onSelect={selectFace}
          onClose={close}
          isFullscreen={false}
        />
      )}
      {face === "preview" && (
        <div className="flex min-h-0 flex-1 flex-col">
          {isExpanded && (
            <motion.div
              {...scrimMotion}
              aria-hidden
              onClick={collapseExpanded}
              className="fixed inset-0 z-overlay bg-scrim/80"
            />
          )}
          <motion.div
            {...viewMotion}
            className={cn(
              "flex min-h-0 flex-1 flex-col",
              isExpanded &&
                "fixed inset-6 z-overlay overflow-hidden rounded-xl border border-border-base shadow-lg",
            )}
          >
            <FilePreviewFace
              onBackToTab={() => selectFace(previewTab)}
              onClosePanel={close}
              isFullscreen={isExpandedOpen}
              onToggleFullscreen={toggleExpanded}
            />
          </motion.div>
        </div>
      )}
      {face === "computer" && (
        <div className="flex min-h-0 flex-1 flex-col">
          <ComputerFace sessionId={sessionId} expert={expert} />
        </div>
      )}
      {isList && (
        <div
          data-panel-scroll
          className={cn(
            "relative min-h-0 flex-1 overflow-x-hidden overflow-y-auto",
            // Every tab's cards start at the same inset; the drill-in views
            // keep the profile's, which hangs its badge from the top edge.
            hidesTabs ? "p-3 pt-0" : "px-5 pt-4 pb-3",
          )}
        >
          {face === "files" && (
            <FilesTab
              sessionId={sessionId}
              expert={expert}
              stack={filesStack}
            />
          )}
          {face === "activity" && (
            <ActivityTab sessionId={sessionId} stack={activityStack} />
          )}
          {(isActivityDetail || isFilesDetail) && (
            <PanelCornerActions closeLabel="Close panel" onClose={close} />
          )}
          {face === "profile" && (
            <>
              <PanelCornerActions
                fullPageHref={expert ? `/team/${expert.id}` : "/team/autopilot"}
                closeLabel="Close panel"
                onClose={close}
              />
              <ProfileFace expert={expert} onBack={backToTabs} />
            </>
          )}
        </div>
      )}
    </RightPanel>
  );
}
