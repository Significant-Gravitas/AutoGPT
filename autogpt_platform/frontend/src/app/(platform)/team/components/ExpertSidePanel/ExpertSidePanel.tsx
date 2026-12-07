"use client";

import { Button } from "@/components/atoms/Button/Button";
import { FullscreenDialog } from "@/components/molecules/FullscreenDialog/FullscreenDialog";
import { Text } from "@/components/atoms/Text/Text";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { ReactNode, useEffect, useState } from "react";
import { RightPanel } from "@/components/layout/RightPanel/RightPanel";
import { useIsMobile } from "@/app/(platform)/copilot/useIsMobile";
import { IdentityAvatar, PanelIdentity } from "./IdentityAvatar";
import { usePanelSidebarCollapse } from "./usePanelSidebarCollapse";

const DEFAULT_PANEL_WIDTH = 520;
const MIN_PANEL_WIDTH = 320;
const MAX_PANEL_VIEWPORT_RATIO = 0.4;

interface Props {
  identity: PanelIdentity | null;
  title: string;
  ariaLabel?: string;
  panelId: string;
  closeLabel: string;
  headerActions?: ReactNode;
  showIdentity?: boolean;
  defaultWidth?: number;
  onClose: () => void;
  children: ReactNode;
}

export function ExpertSidePanel({
  identity,
  title,
  ariaLabel = title,
  panelId,
  closeLabel,
  headerActions,
  showIdentity = true,
  defaultWidth = DEFAULT_PANEL_WIDTH,
  onClose,
  children,
}: Props) {
  const isMobile = useIsMobile();
  const [width, setWidth] = useState(defaultWidth);
  const maxWidth = useMaxPanelWidth();
  const renderedWidth = Math.min(width, maxWidth);
  usePanelSidebarCollapse(identity !== null);

  if (isMobile) {
    if (!identity) return null;
    return (
      <FullscreenDialog title={ariaLabel} onClose={onClose}>
        <PanelHeader
          identity={identity}
          title={title}
          closeLabel={closeLabel}
          actions={headerActions}
          showIdentity={showIdentity}
          // The dialog focuses the close button on open. A hover tooltip on
          // that button would open on focus and then swallow every Escape,
          // so the phone layout keeps the label without the tooltip.
          closeTooltip={false}
          onClose={onClose}
        />
        {children}
      </FullscreenDialog>
    );
  }

  return (
    <RightPanel
      as="aside"
      data-expert-panel={panelId}
      aria-label={ariaLabel}
      open={identity !== null}
      width={renderedWidth}
      onWidthChange={setWidth}
      minWidth={MIN_PANEL_WIDTH}
      maxWidth={maxWidth}
      className="sticky top-0 h-svh self-start"
    >
      {identity ? (
        <PanelHeader
          identity={identity}
          title={title}
          closeLabel={closeLabel}
          actions={headerActions}
          showIdentity={showIdentity}
          onClose={onClose}
        />
      ) : null}
      {children}
    </RightPanel>
  );
}

function useMaxPanelWidth() {
  const [maxWidth, setMaxWidth] = useState(DEFAULT_PANEL_WIDTH);

  useEffect(() => {
    function update() {
      setMaxWidth(
        Math.max(
          MIN_PANEL_WIDTH,
          Math.round(window.innerWidth * MAX_PANEL_VIEWPORT_RATIO),
        ),
      );
    }
    update();
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, []);

  return maxWidth;
}

interface HeaderProps {
  identity: PanelIdentity;
  title: string;
  closeLabel: string;
  actions?: ReactNode;
  showIdentity: boolean;
  closeTooltip?: boolean;
  onClose: () => void;
}

function PanelHeader({
  identity,
  title,
  closeLabel,
  actions,
  showIdentity,
  closeTooltip = true,
  onClose,
}: HeaderProps) {
  return (
    <div className="flex h-[53px] shrink-0 items-center gap-2 border-b border-b-border-base px-3">
      {showIdentity ? (
        <>
          <IdentityAvatar
            identity={identity}
            className="h-7 w-7"
            imageSize={28}
          />
          <Text
            variant="body"
            weight="medium"
            as="h2"
            tone="primary"
            className="min-w-0 flex-1 truncate"
          >
            {title}
          </Text>
        </>
      ) : (
        <span className="flex-1" />
      )}
      {actions}
      <Button
        type="button"
        variant="ghost"
        size="icon-xs"
        shape="sharp"
        leadingIcon={Cancel01Icon}
        aria-label={closeLabel}
        withTooltip={closeTooltip}
        onClick={onClose}
      />
    </div>
  );
}
