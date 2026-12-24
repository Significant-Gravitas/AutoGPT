"use client";

import type { ReactNode } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
  TooltipPortal,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";
import { useCopilotUIStore, type ContextPanelExpert } from "../../store";
import { ComputerIcon, LicenseDraftIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useIsMobile } from "../../useIsMobile";
import { IntegrationsToggle } from "./components/IntegrationsToggle/IntegrationsToggle";
import { useSessionFiles } from "./components/FilesTab/useSessionFiles";

interface Props {
  sessionId?: string | null;
  /** The chat's live expert, whose integrations lead the controls. */
  expert?: ContextPanelExpert | null;
  /** The composer's tab shows the integrations on mobile instead (new
   *  layout, see ComposerPanelTab). */
  hideIntegrationsOnMobile?: boolean;
  /** A Local PC chat runs on the user's own computer and has no cloud
   *  computer to show. */
  hideComputer?: boolean;
  /** A control that leads the row, such as the people in the chat. */
  leading?: ReactNode;
}

// Sized and stroked like the sidebar's nav icons so the chat's top-right
// controls read as the same family. The Buttons' compact-ghost variant
// brings the hover fill the integrations toggle's plain buttons add here.
const toggleClass =
  "shrink-0 rounded-pill transition-[background-color,transform] duration-150 ease-out active:scale-[0.97] motion-reduce:transition-none";

/** The chat's top-right controls: the expert's integrations, the files
 *  toggle and the Computer toggle, each opening its face of the side panel. The
 *  Computer toggle is always there for a chat with a session: the panel's
 *  own "Turn on screen" button lives on that face, so it must be reachable
 *  before any desktop exists. */
export function ContextPanelToggle({
  sessionId = null,
  expert = null,
  hideIntegrationsOnMobile = false,
  hideComputer = false,
  leading = null,
}: Props) {
  const { deliverables, documentCount: liveDocumentCount } =
    useSessionFiles(sessionId);
  const documentCount = Math.max(deliverables.length, liveDocumentCount);
  const isFilesOpen = useCopilotUIStore(
    (s) =>
      s.artifactPanel.isOpen &&
      s.artifactPanel.activeTab === "files" &&
      s.artifactPanel.activeArtifact == null &&
      !s.artifactPanel.isComputerOpen,
  );
  const toggleContextPanelTab = useCopilotUIStore(
    (s) => s.toggleContextPanelTab,
  );
  const isComputerOpen = useCopilotUIStore(
    (s) => s.artifactPanel.isComputerOpen,
  );
  const openComputer = useCopilotUIStore((s) => s.openComputer);
  const closeComputer = useCopilotUIStore((s) => s.closeComputer);
  const isMobile = useIsMobile();
  // The mobile sheet has no computer face to open, and mobile already floats
  // a files button over the chat's top-left corner.
  const showComputerToggle = !!sessionId && !isMobile && !hideComputer;
  const showFilesToggle = !isMobile;
  const showIntegrations = !!expert && !(isMobile && hideIntegrationsOnMobile);

  function handleComputerToggle() {
    // Back to whatever the computer was covering: the preview, the tab, or
    // nothing at all.
    if (isComputerOpen) closeComputer();
    else openComputer();
  }

  if (!leading && !showIntegrations && !showComputerToggle && !showFilesToggle)
    return null;

  return (
    // The same translucent pill as the thread chip on the left (ThreadHeader),
    // level with it and as tall, so the two corners read as one header.
    <div className="mt-3 mr-4 flex shrink-0 items-center gap-1 rounded-pill border border-border-base/70 bg-surface/75 p-1.5 shadow-sm backdrop-blur-md max-lg:shadow-md">
      {leading}
      {showIntegrations && expert && (
        <IntegrationsToggle
          expert={expert}
          className={cn(toggleClass, "hover:bg-surface-hover")}
        />
      )}
      {showFilesToggle && (
        <Tooltip inheritDelay>
          <TooltipTrigger asChild>
            <Button
              type="button"
              variant="compact-ghost"
              size="compact-icon"
              onClick={() => toggleContextPanelTab("files")}
              aria-label={`${isFilesOpen ? "Hide" : "Open"} files${
                documentCount > 0
                  ? ` (${documentCount} ${documentCount === 1 ? "document" : "documents"})`
                  : ""
              }`}
              aria-pressed={isFilesOpen}
              className={cn(
                toggleClass,
                "h-8",
                documentCount > 0 ? "w-auto gap-1 px-2 tabular-nums" : "w-8",
              )}
            >
              <Icon
                icon={LicenseDraftIcon}
                tone="emphasis-soft"
                className="!size-4"
              />
              {documentCount > 0 && (
                <Text
                  variant="small"
                  weight="medium"
                  leading="4"
                  as="span"
                  tone="emphasis-soft"
                >
                  {documentCount}
                </Text>
              )}
            </Button>
          </TooltipTrigger>
          <TooltipPortal>
            <TooltipContent side="bottom">
              {isFilesOpen ? "Hide files" : "Files"}
            </TooltipContent>
          </TooltipPortal>
        </Tooltip>
      )}
      {showComputerToggle && (
        <Tooltip inheritDelay>
          <TooltipTrigger asChild>
            <Button
              type="button"
              variant="compact-ghost"
              size="compact-icon"
              onClick={handleComputerToggle}
              aria-label={isComputerOpen ? "Hide computer" : "Open computer"}
              aria-pressed={isComputerOpen}
              className={cn(toggleClass, "size-8")}
            >
              <Icon
                icon={ComputerIcon}
                tone="emphasis-soft"
                className="!size-4"
              />
            </Button>
          </TooltipTrigger>
          <TooltipPortal>
            <TooltipContent side="bottom">
              {isComputerOpen ? "Hide computer" : "Computer"}
            </TooltipContent>
          </TooltipPortal>
        </Tooltip>
      )}
    </div>
  );
}
