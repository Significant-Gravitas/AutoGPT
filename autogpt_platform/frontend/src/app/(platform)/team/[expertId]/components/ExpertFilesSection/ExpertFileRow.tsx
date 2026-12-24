"use client";

import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Download01Icon } from "@hugeicons/core-free-icons";
import { FileThumbnail } from "@/app/(platform)/artifacts/components/ArtifactsList/ArtifactsTable/FileThumbnail";
import {
  formatFileSize,
  formatRelativeDate,
} from "@/app/(platform)/artifacts/components/ArtifactsList/helpers";
import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { getWorkspaceDownloadHref } from "@/services/org-team/workspace";

interface Props {
  file: WorkspaceFileItem;
}

/** A Files-page style row: thumbnail, name, when and how big. The whole
 *  row opens the file in a new tab. */
export function ExpertFileRow({ file }: Props) {
  return (
    <a
      href={getWorkspaceDownloadHref(
        file.id,
        file.organization_id ?? null,
        file.team_id ?? null,
      )}
      target="_blank"
      rel="noreferrer"
      title={file.name}
      className="group flex items-center gap-3 rounded-xl px-2 py-2 transition-colors hover:bg-surface-muted"
    >
      <FileThumbnail file={file} />
      <span className="flex min-w-0 flex-1 flex-col">
        <OverflowText
          value={file.name}
          variant="body-md"
          weight="medium"
          tone="primary"
          overflow="middle"
          // The link already names the file in its own title.
          tooltip={false}
        />
        <Text variant="small" tone="muted" as="span">
          {formatRelativeDate(file.created_at)} ·{" "}
          {formatFileSize(file.size_bytes)}
        </Text>
      </span>
      <span className="inline-flex shrink-0 text-foreground-subtle opacity-0 transition-opacity group-hover:opacity-100 [@media(hover:none)]:opacity-100">
        <Icon icon={Download01Icon} size={16} aria-hidden />
      </span>
    </a>
  );
}
