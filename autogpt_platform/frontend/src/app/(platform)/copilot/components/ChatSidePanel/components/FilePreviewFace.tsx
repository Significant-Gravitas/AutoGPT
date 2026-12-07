"use client";

import { useState } from "react";
import { useCopilotUIStore } from "../../../store";
import { ArtifactPanelHeader } from "../../ArtifactPanel/components/ArtifactPanelHeader";
import { ArtifactPreview } from "../../ArtifactPanel/components/ArtifactPreview";
import { useArtifactPanel } from "../../ArtifactPanel/useArtifactPanel";

/** A file opened from the files tab, shown inside the panel: Back returns to
 *  the file before it, or to the list. */
export function FilePreviewFace() {
  const {
    activeArtifact,
    history,
    isSourceView,
    classification,
    setIsSourceView,
    clearArtifactPreview,
    goBackArtifact,
    canCopy,
    handleCopy,
    handleDownload,
  } = useArtifactPanel();
  const showContextPanelTab = useCopilotUIStore((s) => s.showContextPanelTab);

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
    setLastShown(live);
  }
  const shown = live ?? lastShown;
  if (!shown) return null;

  function handleBack() {
    if (history.length > 0) goBackArtifact();
    else showContextPanelTab("files");
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-surface select-text">
      <ArtifactPanelHeader
        artifact={shown.artifact}
        classification={shown.classification}
        canGoBack
        showClose={false}
        isSourceView={isSourceView}
        hasSourceToggle={shown.classification.hasSourceToggle}
        canCopy={canCopy}
        onBack={handleBack}
        onClose={clearArtifactPreview}
        onCopy={handleCopy}
        onDownload={handleDownload}
        onSourceToggle={setIsSourceView}
      />
      <ArtifactPreview
        artifact={shown.artifact}
        isSourceView={isSourceView}
        classification={shown.classification}
      />
    </div>
  );
}
