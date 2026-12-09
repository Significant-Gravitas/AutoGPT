"use client";

import {
  ArrowExpandDiagonal01Icon,
  ArrowLeft02Icon,
  ArrowShrinkIcon,
  Cancel01Icon,
  Copy01Icon,
  Download01Icon,
  MinusSignIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Text } from "@/components/atoms/Text/Text";
import { FileTypeIcon } from "../../../ArtifactCard/components/FileTypeIcon";
import { SourceToggle } from "../../../ArtifactPanel/components/SourceToggle";

interface Props {
  fileName: string;
  /** To the file this one was opened from, or the tab it came from. */
  onBack: () => void;
  onClosePanel: () => void;
  isFullscreen: boolean;
  onToggleFullscreen?: () => void;
  /** The scale an image is drawn at; absent for anything but an image. */
  zoomPercent?: number;
  onZoomIn?: () => void;
  onZoomOut?: () => void;
  /** Absent for a file with no source to switch to. */
  isSourceView?: boolean;
  onSourceToggle?: (isSource: boolean) => void;
  onCopy?: () => void;
  onDownload: () => void;
}

/** The one bar over an open file: back and what the file is on the left;
 *  what can be done with it, then the panel's own buttons, on the right. */
export function FileViewerToolbar({
  fileName,
  onBack,
  onClosePanel,
  isFullscreen,
  onToggleFullscreen,
  zoomPercent,
  onZoomIn,
  onZoomOut,
  isSourceView,
  onSourceToggle,
  onCopy,
  onDownload,
}: Props) {
  return (
    <div className="flex h-11 shrink-0 items-center gap-2 border-b border-border-base bg-surface px-3">
      <Button
        variant="ghost"
        size="icon-bar"
        shape="soft"
        leadingIcon={ArrowLeft02Icon}
        onClick={onBack}
        aria-label="Back"
        className="shrink-0"
      />
      <div className="flex min-w-0 flex-1 items-center gap-2">
        <FileTypeIcon fileName={fileName} size={20} />
        <OverflowText
          value={fileName}
          variant="body"
          tone="secondary"
          overflow="middle"
        />
      </div>
      <div className="flex shrink-0 items-center gap-0.5">
        {zoomPercent !== undefined && (
          <div className="mr-1 flex items-center gap-0.5">
            <Button
              variant="ghost"
              size="icon-bar"
              shape="soft"
              leadingIcon={MinusSignIcon}
              onClick={onZoomOut}
              aria-label="Zoom out"
            />
            <Text
              as="span"
              variant="body-sm"
              tone="secondary"
              tabular
              className="w-11 text-center"
              aria-live="polite"
            >
              {zoomPercent}%
            </Text>
            <Button
              variant="ghost"
              size="icon-bar"
              shape="soft"
              leadingIcon={PlusSignIcon}
              onClick={onZoomIn}
              aria-label="Zoom in"
            />
          </div>
        )}
        {onSourceToggle && (
          <div className="mr-1">
            <SourceToggle
              isSourceView={isSourceView ?? false}
              onToggle={onSourceToggle}
            />
          </div>
        )}
        {onCopy && (
          <Button
            variant="ghost"
            size="icon-bar"
            shape="soft"
            leadingIcon={Copy01Icon}
            onClick={onCopy}
            aria-label="Copy"
          />
        )}
        <Button
          variant="ghost"
          size="icon-bar"
          shape="soft"
          leadingIcon={Download01Icon}
          onClick={onDownload}
          aria-label="Download"
        />
        {onToggleFullscreen && (
          <Button
            variant="ghost"
            size="icon-bar"
            shape="soft"
            leadingIcon={
              isFullscreen ? ArrowShrinkIcon : ArrowExpandDiagonal01Icon
            }
            onClick={onToggleFullscreen}
            aria-label={isFullscreen ? "Exit fullscreen" : "Enter fullscreen"}
          />
        )}
        <Button
          variant="ghost"
          size="icon-bar"
          shape="soft"
          leadingIcon={Cancel01Icon}
          onClick={onClosePanel}
          aria-label="Close panel"
        />
      </div>
    </div>
  );
}
