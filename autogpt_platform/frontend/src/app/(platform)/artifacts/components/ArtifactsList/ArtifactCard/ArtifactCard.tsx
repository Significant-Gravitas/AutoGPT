"use client";

import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { motion, useReducedMotion } from "framer-motion";
import type { Variants } from "framer-motion";
import { useFileDrag } from "../../WorkspaceFolders/useFileDrag";
import { ExpertBadge } from "../ExpertBadge";
import { FileActionsMenu } from "../FileActionsMenu";
import { FileSource } from "../FileSource";
import {
  formatFileSize,
  formatRelativeDate,
  getFileTypeIcon,
  formatFullDate,
  getFileTypeLabel,
} from "../helpers";
import { STAGGER_CAP, STAGGER_STEP_S } from "../ArtifactsTable/row-layout";
import { CardPreview } from "./CardPreview";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  file: WorkspaceFileItem;
  /** The folder the listing is scoped to; `null` outside any folder. */
  currentFolderId: string | null;
  onOpen: (file: WorkspaceFileItem) => void;
  /** Position in the grid; drives the small entrance stagger. */
  index?: number;
}

// Cards animate on their own mount so one added by an upload or a refetch
// is never left in its hidden start state (see row-layout.ts).
const CARD_VARIANTS: Variants = {
  hidden: { opacity: 0, y: 8, scale: 0.98, filter: "blur(8px)" },
  show: (index: number = 0) => ({
    opacity: 1,
    y: 0,
    scale: 1,
    filter: "blur(0px)",
    transition: {
      duration: duration.slower,
      ease: ease.emphasized,
      delay: Math.min(index, STAGGER_CAP) * STAGGER_STEP_S,
    },
  }),
};

const REDUCED_CARD_VARIANTS: Variants = {
  hidden: { opacity: 0 },
  show: { opacity: 1, transition: { duration: duration.base } },
};

export function ArtifactCard({
  file,
  currentFolderId,
  onOpen,
  index = 0,
}: Props) {
  const typeIcon = getFileTypeIcon(file.mime_type, file.name);
  const reduceMotion = useReducedMotion();
  const { handleDragStart, handleDragEnd } = useFileDrag([file.id], file.name);

  return (
    <motion.li
      variants={reduceMotion ? REDUCED_CARD_VARIANTS : CARD_VARIANTS}
      custom={index}
      initial={reduceMotion ? false : "hidden"}
      animate="show"
      className="group relative flex flex-col overflow-hidden rounded-2xl border border-border-base bg-surface transition-colors will-change-[transform,opacity,filter] hover:border-border-strong"
      data-testid="artifacts-list-item"
      draggable
      onDragStartCapture={handleDragStart}
      onDragEndCapture={handleDragEnd}
    >
      {/* Full-card click target: opening the file is the primary action.
          Sits behind the content (z-base); the content is pointer-events-none so
          clicks fall through. The few parts that take the pointer back (text
          with a tooltip, the chat link, the kebab menu) bubble their clicks to
          the content, which opens the file too unless they stop them. */}
      <button
        type="button"
        onClick={() => onOpen(file)}
        aria-label={`Open ${file.name}`}
        className="absolute inset-0 z-base cursor-pointer"
        data-testid="artifacts-card-open"
      />
      <div
        className="pointer-events-none relative z-raised cursor-pointer"
        onClick={() => onOpen(file)}
      >
        <CardPreview file={file} />
        <div className="flex items-center gap-3 p-3">
          <span className="flex shrink-0 text-foreground-tertiary">
            <Icon icon={typeIcon} size={20} />
          </span>
          <div className="flex min-w-0 flex-1 flex-col">
            <Text
              variant="body"
              weight="medium"
              tone="primary"
              className="truncate"
              title={file.name}
            >
              {file.name}
            </Text>
            <div className="flex min-w-0 items-center gap-2">
              <Text variant="small" tone="muted" className="truncate">
                {getFileTypeLabel(file.mime_type, file.name)} ·{" "}
                {formatFileSize(file.size_bytes)} ·{" "}
                <span
                  className="pointer-events-auto"
                  title={formatFullDate(file.created_at)}
                  data-testid="artifacts-card-date"
                >
                  {formatRelativeDate(file.created_at)}
                </span>
              </Text>
              <ExpertBadge expertId={file.expert_id} className="shrink-0" />
            </div>
            <FileSource file={file} currentFolderId={currentFolderId} />
          </div>
          {/* The menu and its dialogs portal out of the card in the DOM, but
              React events still bubble through the component tree. */}
          <div
            className="pointer-events-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <FileActionsMenu file={file} />
          </div>
        </div>
      </div>
    </motion.li>
  );
}
