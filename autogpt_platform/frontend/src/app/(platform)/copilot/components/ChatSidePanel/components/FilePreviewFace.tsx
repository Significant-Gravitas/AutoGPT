"use client";

import { useState } from "react";
import { ArtifactPreview } from "../../ArtifactPanel/components/ArtifactPreview";
import { useArtifactPanel } from "../../ArtifactPanel/useArtifactPanel";
import { FileViewerFooter } from "./FileViewer/FileViewerFooter";
import { FileViewerToolbar } from "./FileViewer/FileViewerToolbar";
import { type ImageMetrics, stepZoom } from "./FileViewer/helpers";
import { ImageStage } from "./FileViewer/ImageStage";

/** A file opened from a tab, shown inside the panel under its own tab: a
 *  bar naming it, the file on a stage, and a strip saying what it is. */
export function FilePreviewFace() {
  const {
    activeArtifact,
    history,
    isSourceView,
    classification,
    setIsSourceView,
    goBackArtifact,
    canCopy,
    handleCopy,
    handleDownload,
  } = useArtifactPanel();
  const [zoom, setZoom] = useState<number | null>(null);
  const [metrics, setMetrics] = useState<ImageMetrics | null>(null);

  // The store drops the file the moment the panel closes; keep the last one
  // on screen while it slides shut.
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
    // Another file starts fitted, whatever the last one was zoomed to.
    if (lastShown?.artifact.id !== live.artifact.id) {
      setZoom(null);
      setMetrics(null);
    }
    setLastShown(live);
  }
  const shown = live ?? lastShown;
  if (!shown) return null;

  const { artifact } = shown;
  const isImage = shown.classification.type === "image" && !artifact.expert;
  const scale = zoom ?? metrics?.fitScale ?? 1;

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-surface select-text">
      <FileViewerToolbar
        fileName={artifact.title}
        onBack={history.length > 0 ? goBackArtifact : undefined}
        zoomPercent={isImage && metrics ? Math.round(scale * 100) : undefined}
        onZoomIn={() => setZoom(stepZoom(scale, "in"))}
        onZoomOut={() => setZoom(stepZoom(scale, "out"))}
        isSourceView={isSourceView}
        onSourceToggle={
          shown.classification.hasSourceToggle ? setIsSourceView : undefined
        }
        onCopy={canCopy ? handleCopy : undefined}
        onDownload={handleDownload}
      />
      {isImage ? (
        <ImageStage
          key={artifact.sourceUrl}
          src={artifact.sourceUrl}
          alt={artifact.title}
          zoom={zoom}
          onMetrics={setMetrics}
        />
      ) : (
        <ArtifactPreview
          artifact={artifact}
          isSourceView={isSourceView}
          classification={shown.classification}
        />
      )}
      <FileViewerFooter
        fileName={artifact.title}
        typeLabel={shown.classification.label}
        sizeBytes={artifact.sizeBytes}
        image={isImage ? metrics : null}
        isFitted={zoom === null}
        onToggleFit={() => setZoom(zoom === null ? 1 : null)}
      />
    </div>
  );
}
