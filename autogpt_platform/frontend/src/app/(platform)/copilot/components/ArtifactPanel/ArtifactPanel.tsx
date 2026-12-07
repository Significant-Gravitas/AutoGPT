"use client";

import { useState } from "react";
import { Drawer } from "vaul";
import { MIN_ARTIFACT_PANEL_WIDTH, PANEL_RESERVED_WIDTH } from "../../store";
import { RightPanel } from "@/components/layout/RightPanel/RightPanel";
import { ArtifactPreview } from "./components/ArtifactPreview";
import { ArtifactPanelHeader } from "./components/ArtifactPanelHeader";
import { ComputerPanelContent } from "./components/ComputerPanelContent";
import { useArtifactPanel } from "./useArtifactPanel";
import { useArtifactFullscreen } from "./useArtifactFullscreen";

interface Props {
  mobile?: boolean;
  /** Enables the Computer face: the chat whose sandboxes the panel can show. */
  sessionId?: string | null;
}

export function ArtifactPanel({ mobile, sessionId }: Props) {
  const {
    activeArtifact,
    history,
    isSourceView,
    classification,
    setIsSourceView,
    closeArtifactPanel,
    clearArtifactPreview,
    goBackArtifact,
    showFilesTab,
    canCopy,
    handleCopy,
    handleDownload,
    artifactPanelWidth,
    setArtifactPanelWidth,
    mode,
    isComputerOpen,
    setArtifactPanelMode,
  } = useArtifactPanel();
  const {
    fullscreenRef,
    isFullscreen,
    canFullscreen,
    toggleFullscreen,
    exitFullscreen,
  } = useArtifactFullscreen();
  const showComputer = !!sessionId && mode === "computer" && isComputerOpen;

  // Hold the last live artifact so both the mobile drawer and the desktop
  // panel can keep rendering its contents while the close animation plays —
  // by then `activeArtifact` is already null, and unmounting outright would
  // snap the panel shut without animating.
  const live =
    activeArtifact && classification
      ? { artifact: activeArtifact, classification }
      : null;
  const [lastShown, setLastShown] = useState(live);
  if (
    live &&
    (lastShown?.artifact !== live.artifact ||
      lastShown.classification !== live.classification)
  ) {
    setLastShown(live);
  }
  const shown = live ?? lastShown;

  const showDesktopPanel =
    !mobile && ((!!activeArtifact && !!classification) || showComputer);

  if (mobile) {
    if (!shown) return null;

    return (
      <Drawer.Root
        open={!!activeArtifact && !!classification}
        onOpenChange={(open) => !open && clearArtifactPreview()}
        direction="right"
        handleOnly
        noBodyStyles
        modal={false}
      >
        <Drawer.Portal>
          {/* Manual backdrop — vaul's Drawer.Overlay wraps RemoveScroll, which
              adds padding-right to compensate for scrollbar removal. Our layout
              scrolls internally (no body scrollbar), so that padding visibly
              shifts the underlying page. modal={false} disables RemoveScroll;
              we render our own backdrop with click-to-close. */}
          <div
            onClick={clearArtifactPreview}
            // oxlint-disable-next-line design-system/no-arbitrary-values -- a light 2px backdrop blur; backdrop-blur-sm is 4px
            className="fixed inset-0 z-drawer-scrim bg-scrim/20 backdrop-blur-[2px]"
            aria-hidden="true"
          />
          <Drawer.Content
            // !select-text beats the user-select:none vaul injects on its drawer.
            className="fixed top-0 right-0 z-drawer flex h-full w-full flex-col overflow-hidden bg-surface shadow-xl !select-text outline-none"
            aria-describedby={undefined}
          >
            <Drawer.Title className="sr-only">
              {shown.artifact.title}
            </Drawer.Title>
            <ArtifactPanelHeader
              artifact={shown.artifact}
              classification={shown.classification}
              canGoBack={history.length > 0}
              isSourceView={isSourceView}
              hasSourceToggle={shown.classification.hasSourceToggle}
              canCopy={canCopy}
              onBack={goBackArtifact}
              onClose={clearArtifactPreview}
              onCopy={handleCopy}
              onDownload={handleDownload}
              onOpenFiles={showFilesTab}
              onSourceToggle={setIsSourceView}
            />
            <ArtifactPreview
              artifact={shown.artifact}
              isSourceView={isSourceView}
              classification={shown.classification}
            />
          </Drawer.Content>
        </Drawer.Portal>
      </Drawer.Root>
    );
  }

  function closeDesktopPanel() {
    if (sessionId) {
      closeArtifactPanel();
      return;
    }
    clearArtifactPreview();
  }

  function runAfterFullscreenExit(action: () => void) {
    if (document.fullscreenElement !== fullscreenRef.current) {
      action();
      return;
    }
    void exitFullscreen().then((didExit) => {
      if (didExit) action();
    });
  }

  function handleDesktopClose() {
    runAfterFullscreenExit(closeDesktopPanel);
  }

  function handleOpenFiles() {
    runAfterFullscreenExit(showFilesTab);
  }

  return (
    <RightPanel
      data-artifact-panel
      variant="card"
      open={showDesktopPanel && (!!shown || showComputer)}
      width={artifactPanelWidth}
      onWidthChange={setArtifactPanelWidth}
      minWidth={MIN_ARTIFACT_PANEL_WIDTH}
      reservedWidth={PANEL_RESERVED_WIDTH}
      fitToRow
      contentRef={fullscreenRef}
      isFullscreen={isFullscreen}
      className="select-text"
    >
      <ArtifactPanelHeader
        artifact={
          showComputer ? (activeArtifact ?? null) : (shown?.artifact ?? null)
        }
        classification={
          showComputer ? classification : (shown?.classification ?? null)
        }
        mode={showComputer ? "computer" : "artifact"}
        showModeSwitch={!!sessionId}
        onModeChange={setArtifactPanelMode}
        isFullscreen={isFullscreen}
        onToggleFullscreen={canFullscreen ? toggleFullscreen : undefined}
        canGoBack={history.length > 0}
        isSourceView={isSourceView}
        hasSourceToggle={shown?.classification.hasSourceToggle ?? false}
        canCopy={canCopy}
        onBack={goBackArtifact}
        onClose={handleDesktopClose}
        onCopy={handleCopy}
        onDownload={handleDownload}
        onOpenFiles={handleOpenFiles}
        onSourceToggle={setIsSourceView}
      />
      {showComputer && sessionId ? (
        <ComputerPanelContent sessionId={sessionId} />
      ) : shown ? (
        <ArtifactPreview
          artifact={shown.artifact}
          isSourceView={isSourceView}
          classification={shown.classification}
        />
      ) : null}
    </RightPanel>
  );
}
