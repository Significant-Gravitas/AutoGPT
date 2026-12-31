"use client";

import { ReachMessages } from "@/components/molecules/Toast/components/MessageLayer/ReachMessages";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { Drawer } from "vaul";
import { MIN_ARTIFACT_PANEL_WIDTH, PANEL_RESERVED_WIDTH } from "../../store";
import { PanelResizeHandle } from "../PanelResizeHandle";
import { ArtifactPreview } from "./components/ArtifactPreview";
import { ArtifactPanelHeader } from "./components/ArtifactPanelHeader";
import { ComputerPanelContent } from "./components/ComputerPanelContent";
import { useArtifactPanel } from "./useArtifactPanel";
import { useArtifactFullscreen } from "./useArtifactFullscreen";
import { duration, ease } from "@/components/styles/motion";

// Matched to the context panel so the two side rails move as one system.
const PANEL_DURATION = duration.slow;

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

  // The stored width is a preference, not a guarantee: the panel is shrink-0,
  // so on narrow viewports it would overflow the flex row and get clipped on
  // the right. Clamp the rendered width to the space the row actually leaves
  // (same reservation the resize handle uses while dragging); the stored
  // width is left untouched and applies again once the viewport grows.
  const panelRef = useRef<HTMLDivElement>(null);
  const [availableWidth, setAvailableWidth] = useState<number | null>(null);
  const [isResizing, setIsResizing] = useState(false);
  const shouldReduceMotion = useReducedMotion();
  const showDesktopPanel =
    !mobile && ((!!activeArtifact && !!classification) || showComputer);
  useEffect(() => {
    if (!showDesktopPanel || typeof ResizeObserver === "undefined") return;
    const parent = panelRef.current?.parentElement;
    if (!parent) return;
    const update = () =>
      setAvailableWidth(parent.offsetWidth - PANEL_RESERVED_WIDTH);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(parent);
    return () => {
      observer.disconnect();
      // Drop the measurement on close so a reopen after a viewport resize
      // never renders a frame with a stale width.
      setAvailableWidth(null);
    };
  }, [showDesktopPanel]);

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
            <ReachMessages />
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

  // jsdom reports offsetWidth 0 — treat non-positive readings as "unknown"
  // and fall back to the stored width.
  const renderedWidth =
    availableWidth == null || availableWidth <= 0
      ? artifactPanelWidth
      : Math.min(artifactPanelWidth, availableWidth);

  // Width is the animated property because the panel pushes the chat column
  // rather than overlaying it. Dragging the handle bypasses the tween — a
  // queued 300ms tween per pointer move would trail the cursor.
  const transition =
    shouldReduceMotion || isResizing
      ? { duration: 0 }
      : { duration: PANEL_DURATION, ease: ease.drawer };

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
    <AnimatePresence initial={false}>
      {showDesktopPanel && (shown || showComputer) && (
        <motion.div
          ref={panelRef}
          data-artifact-panel
          initial={{ width: 0, opacity: 0 }}
          animate={{ width: renderedWidth, opacity: 1 }}
          exit={{ width: 0, opacity: 0 }}
          transition={transition}
          className="relative h-full shrink-0 bg-surface-muted select-text"
        >
          {/* Sibling of the clip, not a child of it: the handle straddles the
              border, so clipping it here would halve the drag target. */}
          <PanelResizeHandle
            panelSelector="[data-artifact-panel]"
            onWidthChange={setArtifactPanelWidth}
            onResizingChange={setIsResizing}
            minWidth={MIN_ARTIFACT_PANEL_WIDTH}
          />
          <div className="h-full overflow-hidden p-2 pl-1">
            {/* Fixed inner width so the header and content keep their final
                layout while the shell widens — nothing reflows mid-tween. */}
            <div
              ref={fullscreenRef}
              style={{
                width: isFullscreen
                  ? "100%"
                  : `calc(${renderedWidth}px - 0.75rem)`,
              }}
              className="flex h-full min-h-0 flex-col overflow-hidden rounded-xl border border-border-base bg-surface shadow-sm [&:fullscreen]:rounded-none [&:fullscreen]:border-0"
            >
              <ArtifactPanelHeader
                artifact={
                  showComputer
                    ? (activeArtifact ?? null)
                    : (shown?.artifact ?? null)
                }
                classification={
                  showComputer
                    ? classification
                    : (shown?.classification ?? null)
                }
                mode={showComputer ? "computer" : "artifact"}
                showModeSwitch={!!sessionId}
                onModeChange={setArtifactPanelMode}
                isFullscreen={isFullscreen}
                onToggleFullscreen={
                  canFullscreen ? toggleFullscreen : undefined
                }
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
            </div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
