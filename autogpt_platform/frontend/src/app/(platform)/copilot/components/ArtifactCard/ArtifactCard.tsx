"use client";

import { Download01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { useStableCallback } from "@/hooks/useStableCallback";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useEffect } from "react";
import type { ArtifactRef } from "../../store";
import { useCopilotUIStore } from "../../store";
import { downloadArtifact } from "../ArtifactPanel/downloadArtifact";
import { classifyArtifact } from "../ArtifactPanel/helpers";
import { FileTypeIcon } from "./components/FileTypeIcon";

interface Props {
  artifact: ArtifactRef;
  /** Read-only mode: opt out of the side-effects that only make sense
   *  for the owner (auto-registering with the artifact panel so a
   *  newly arriving file can pop the panel open).
   *
   *  Click behaviour is unchanged from the owner case: an openable
   *  artifact still calls ``openArtifact`` and renders inside
   *  ``ArtifactPanel`` (the public share viewer mounts the panel too),
   *  while a non-openable asset falls back to a direct download.  In
   *  other words, ``readOnly`` does NOT force every click to download
   *  — that's only true for non-openable assets, regardless of mode. */
  readOnly?: boolean;
}

export function ArtifactCard({ artifact, readOnly }: Props) {
  const isActive = useCopilotUIStore(
    (s) => s.artifactPanel.activeArtifact?.id === artifact.id,
  );
  const openArtifact = useCopilotUIStore((s) => s.openArtifact);
  const registerArtifactForAutoOpen = useCopilotUIStore(
    (s) => s.registerArtifactForAutoOpen,
  );

  // Register this artifact on mount — the store decides whether to auto-open.
  // Fires once per artifact ID; subsequent renders with the same ID are no-ops
  // in the store (knownIds check).
  // Skipped in readOnly mode — the share viewer has no panel for auto-open
  // to target, and registering would just pollute the store.
  const registerForAutoOpen = useStableCallback(() => {
    registerArtifactForAutoOpen(artifact);
  });
  useEffect(() => {
    if (readOnly) return;
    registerForAutoOpen();
  }, [artifact.id, artifact.mimeType, registerArtifactForAutoOpen, readOnly]);

  const classification = classifyArtifact(
    artifact.mimeType,
    artifact.title,
    artifact.sizeBytes,
  );

  function handleDownload() {
    downloadArtifact(artifact).catch(() => {
      toast({
        title: "Download failed",
        description: "Couldn't fetch the file.",
        variant: "destructive",
      });
    });
  }

  const size = formatSize(artifact.sizeBytes);

  return (
    <div
      className={cn(
        // oxlint-disable-next-line design-system/no-arbitrary-values -- duration-500 would also slow the hover colour transition
        "flex w-full min-w-0 items-center gap-1 rounded-xl border bg-surface py-1.5 pr-1 pl-2 transition-colors animate-in [animation-duration:500ms] fade-in fill-mode-both slide-in-from-bottom-2 focus-within:bg-surface-muted hover:bg-surface-muted",
        classification.openable && isActive
          ? "border-brand/40 bg-accent-surface/50"
          : "border-border-base",
      )}
    >
      {/* The card previews the file in the side panel (or downloads one that
          cannot be previewed); its own button always downloads. */}
      <button
        type="button"
        onClick={
          classification.openable
            ? () => openArtifact(artifact)
            : handleDownload
        }
        className="flex min-w-0 flex-1 items-center gap-2.5 text-left focus-visible:outline-none"
      >
        <FileTypeIcon fileName={artifact.title} />
        <span className="flex min-w-0 flex-1 flex-col">
          <OverflowText
            value={artifact.title}
            variant="body"
            weight="medium"
            tone="primary"
            overflow="middle"
          />
          {size && (
            <Text as="span" variant="caption-sm" tone="subtle">
              {size}
            </Text>
          )}
        </span>
      </button>
      <Button
        type="button"
        variant="ghost"
        tone="quiet"
        size="icon-bar"
        shape="soft"
        leadingIcon={Download01Icon}
        aria-label={`Download ${artifact.title}`}
        onClick={handleDownload}
        className="shrink-0"
      />
    </div>
  );
}

function formatSize(bytes?: number): string {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
