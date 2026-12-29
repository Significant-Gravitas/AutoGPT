"use client";

import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { PreviewBody } from "../ArtifactCard/CardPreview";
import {
  formatDayLabel,
  formatFileSize,
  getFileTypeIcon,
  getFileTypeLabel,
  getPreviewKind,
} from "../helpers";

interface Props {
  file: WorkspaceFileItem;
}

// Wide enough that the backend thumbnail stays sharp on 2x displays.
export const PREVIEW_IMAGE_WIDTH = 800;

export function FilePreviewCard({ file }: Props) {
  const kind = getPreviewKind(file.mime_type, file.size_bytes, file.name);

  return (
    <div className="w-80 overflow-hidden" data-testid="artifacts-preview-card">
      <div className="relative aspect-[16/10] overflow-hidden border-b border-border-base bg-surface-muted">
        <PreviewBody file={file} kind={kind} imageWidth={PREVIEW_IMAGE_WIDTH} />
      </div>
      <div className="flex items-center gap-3 p-3">
        <span className="flex shrink-0 text-foreground-tertiary">
          <Icon icon={getFileTypeIcon(file.mime_type, file.name)} size={20} />
        </span>
        <div className="flex min-w-0 flex-1 flex-col">
          {/* Whole and wrapped: the card cannot be hovered, so a cut name
              would have no way to be read in full. */}
          <Text
            variant="body"
            weight="medium"
            as="span"
            tone="primary"
            className="break-all"
          >
            {file.name}
          </Text>
          <Text variant="small" as="span" tone="muted" className="truncate">
            {getFileTypeLabel(file.mime_type, file.name)} ·{" "}
            {formatFileSize(file.size_bytes)} ·{" "}
            {formatDayLabel(file.created_at)}
          </Text>
        </div>
      </div>
    </div>
  );
}
