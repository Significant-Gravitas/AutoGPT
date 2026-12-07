"use client";

import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
  TooltipPortal,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";
import { useCopilotUIStore, type ContextPanelExpert } from "../../store";
import { PanelRightIcon, AccountSetting01Icon } from "@hugeicons/core-free-icons";
import { useEffect } from "react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useIsMobile } from "../../useIsMobile";
import { IntegrationsToggle } from "./components/IntegrationsToggle/IntegrationsToggle";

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
  /** From `lg` up the controls sit bare in the chat's header bar instead of
   *  floating in their own pill. */
  flatOnDesktop?: boolean;
}

// Sized and stroked like the sidebar's nav icons so the chat's top-right
// controls read as the same family. The Buttons' compact-ghost variant
// brings the hover fill the integrations toggle's plain buttons add here.
// The control whose view the side panel is showing stays filled.
const ACTIVE_CLASS = "bg-surface-active text-foreground-strong";

const toggleClass =
  "shrink-0 rounded-pill transition-[background-color,transform] duration-150 ease-out active:scale-[0.97] motion-reduce:transition-none";

/** The chat's top-right controls: the expert's integrations, which open the
 *  side panel on its tools, and the toggle that opens or hides the panel. */
export function ContextPanelToggle({
  sessionId = null,
  expert = null,
  hideIntegrationsOnMobile = false,
  hideComputer = false,
  flatOnDesktop = false,
}: Props) {
  const isPanelOpen = useCopilotUIStore((s) => s.artifactPanel.isOpen);
  const toggleContextPanel = useCopilotUIStore((s) => s.toggleContextPanel);
  const toggleContextPanelTab = useCopilotUIStore(
    (s) => s.toggleContextPanelTab,
  );
  const isProfileOpen = useCopilotUIStore(
    (s) =>
      s.artifactPanel.isOpen &&
      s.artifactPanel.activeTab === "profile" &&
      s.artifactPanel.activeArtifact == null &&
      !s.artifactPanel.isComputerOpen,
  );
  const isTabsOpen = isPanelOpen && !isProfileOpen;
  const showContextPanelTab = useCopilotUIStore((s) => s.showContextPanelTab);

  // From the profile the panel button leads to the chat's tabs; otherwise it
  // opens or hides the panel.
  function handlePanelToggle() {
    if (isProfileOpen) showContextPanelTab("files");
    else toggleContextPanel();
  }
  const setComputerAvailable = useCopilotUIStore(
    (s) => s.setComputerAvailable,
  );
  const isMobile = useIsMobile();
  // Mobile already floats a files button over the chat's top-left corner.
  const showPanelToggle = !isMobile;
  const showIntegrations = !!expert && !(isMobile && hideIntegrationsOnMobile);

  // The panel's Computer tab follows the chat: a Local PC chat has none.
  useEffect(() => {
    setComputerAvailable(!hideComputer);
    return () => setComputerAvailable(true);
  }, [hideComputer, setComputerAvailable]);

  if (!showIntegrations && !showPanelToggle) return null;


  return (
    // The same translucent pill as the thread chip on the left (ThreadHeader),
    // level with it and as tall, so the two corners read as one header.
    <div
      className={cn(
        "mt-3 mr-4 flex shrink-0 items-center gap-1 rounded-pill border border-border-base/70 bg-surface/75 p-1.5 shadow-sm backdrop-blur-md max-lg:shadow-md",
        flatOnDesktop &&
          "lg:mt-0 lg:h-11 lg:border-transparent lg:bg-transparent lg:p-0 lg:shadow-none lg:backdrop-blur-none",
      )}
    >
      {showIntegrations && expert && (
        <IntegrationsToggle
          expert={expert}
          className={cn(
            toggleClass,
            "hover:bg-surface-hover",
            // The header bar reaches integrations through the panel's Tools
            // tab and the profile instead.
            flatOnDesktop && "lg:hidden",
          )}
        />
      )}
      {showPanelToggle && (
        <Button
          type="button"
          variant="ghost"
          size="icon-bar"
          shape="soft"
          leadingIcon={AccountSetting01Icon}
          onClick={() => toggleContextPanelTab("profile")}
          aria-label={isProfileOpen ? "Hide profile" : "Profile"}
          aria-pressed={isProfileOpen}
          className={cn("shrink-0", isProfileOpen && ACTIVE_CLASS)}
        />
      )}
      {showPanelToggle && (
        <Tooltip inheritDelay>
          <TooltipTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              size="icon-bar"
              shape="soft"
              withTooltip={false}
              leadingIcon={PanelRightIcon}
              onClick={handlePanelToggle}
              aria-label={isTabsOpen ? "Hide panel" : "Open panel"}
              aria-pressed={isTabsOpen}
              className={cn("shrink-0", isTabsOpen && ACTIVE_CLASS)}
            />
          </TooltipTrigger>
          <TooltipPortal>
            <TooltipContent side="bottom">
              {isTabsOpen ? "Hide panel" : "Files, activity and more"}
            </TooltipContent>
          </TooltipPortal>
        </Tooltip>
      )}
    </div>
  );
}
