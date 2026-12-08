"use client";

import { Text } from "@/components/atoms/Text/Text";
import { extensionOf, formatBytes, type ImageMetrics } from "./helpers";

interface Props {
  fileName: string;
  /** Shown when the name has no extension to go by. */
  typeLabel: string;
  sizeBytes?: number;
  /** Set for an image once it has loaded. */
  image?: ImageMetrics | null;
  isFitted?: boolean;
  onToggleFit?: () => void;
}

/** The strip under an open file: what kind of file it is and how big, and
 *  for an image its size in pixels and the switch between fitted and 1:1. */
export function FileViewerFooter({
  fileName,
  typeLabel,
  sizeBytes,
  image,
  isFitted,
  onToggleFit,
}: Props) {
  const about = [extensionOf(fileName) || typeLabel, formatBytes(sizeBytes)]
    .filter(Boolean)
    .join(" · ");

  return (
    <div className="flex h-8 shrink-0 items-center gap-3 border-t border-border-base bg-surface px-3">
      <Text
        as="span"
        variant="small"
        tone="muted"
        className="min-w-0 flex-1 truncate"
      >
        {about}
      </Text>
      {image && onToggleFit && (
        <button
          type="button"
          onClick={onToggleFit}
          aria-label={isFitted ? "Show at actual size" : "Fit to panel"}
          className="rounded-sm px-1 text-caption font-medium text-foreground-secondary transition-colors duration-fast ease-out hover:text-foreground-strong focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
        >
          {isFitted ? "1:1" : "Fit"}
        </button>
      )}
      {image && (
        <Text as="span" variant="small" tone="muted" tabular>
          {image.naturalWidth} × {image.naturalHeight}
        </Text>
      )}
    </div>
  );
}
