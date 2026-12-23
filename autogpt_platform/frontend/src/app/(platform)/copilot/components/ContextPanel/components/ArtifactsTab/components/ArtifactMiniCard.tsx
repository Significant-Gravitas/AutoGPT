"use client";

import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Download04Icon } from "@hugeicons/core-free-icons";
import { classifyArtifact } from "../../../../ArtifactPanel/helpers";
import { formatFileSize, formatFileTimestamp } from "../../FilesTab/helpers";
import type { SessionFile } from "../../FilesTab/useSessionFiles";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  file: SessionFile;
  onOpen: (file: SessionFile) => void;
  onDownload: (file: SessionFile) => void;
}

export function ArtifactMiniCard({ file, onOpen, onDownload }: Props) {
  const { item } = file;
  const fileIcon = classifyArtifact(item.mime_type ?? null, item.name).icon;

  return (
    <div className="group relative flex items-center gap-2.5 rounded-2xl bg-surface px-3.5 py-2.5 smooth-shadow-ring-sm transition-transform duration-150 ease-out hover:-translate-y-px motion-reduce:transition-none">
      <button
        type="button"
        onClick={() => onOpen(file)}
        className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
        title={item.name}
      >
        <Icon icon={fileIcon} size={18} tone="muted" className="shrink-0" />
        <span className="flex min-w-0 flex-col">
          <OverflowText
            value={item.name}
            variant="body"
            weight="medium"
            leading="5"
            tone="emphasis"
            overflow="middle"
            tooltip={false}
          />
          <Text
            variant="small"
            leading="4"
            as="span"
            tone="subtle"
            className="truncate"
          >
            {formatFileSize(item.size_bytes ?? 0)} ·{" "}
            {formatFileTimestamp(item.created_at)}
          </Text>
        </span>
      </button>
      <button
        type="button"
        onClick={() => onDownload(file)}
        aria-label={`Download ${item.name}`}
        className="shrink-0 rounded-pill p-1 text-foreground-disabled opacity-0 transition-opacity duration-150 ease-out group-hover:opacity-100 hover:text-foreground-secondary focus-visible:opacity-100 motion-reduce:transition-none [@media(hover:none)]:opacity-100"
      >
        <Icon icon={Download04Icon} size={16} />
      </button>
    </div>
  );
}
