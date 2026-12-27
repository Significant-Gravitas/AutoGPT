"use client";

import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { getFileTypeIcon } from "@/app/(platform)/artifacts/components/ArtifactsList/helpers";
import { isPreviewableImage } from "../../ArtifactPanel/helpers";
import { ChipThumbnail } from "./ChipThumbnail";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import {
  type Attachment,
  attachmentKey,
  attachmentName,
} from "../../../helpers/workspaceAttachments";
import { folderSummary } from "@/app/(platform)/artifacts/components/WorkspaceFolders/folderTree";
import {
  Cancel01Icon,
  Folder01Icon,
  Loading03Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  attachments: Attachment[];
  onRemove: (index: number) => void;
  isUploading?: boolean;
  /** Card composer chips: white with a hairline ring, sitting inside the
   *  frame's own padding. */
  stacked?: boolean;
}

// ease-out so chips settle naturally; kept under 300ms (Emil's timing rules).
const DURATION = duration.base;

export function FileChips({
  attachments,
  onRemove,
  isUploading,
  stacked = false,
}: Props) {
  const reduceMotion = useReducedMotion();

  return (
    <AnimatePresence initial={false}>
      {attachments.length > 0 && (
        <motion.div
          key="file-chips-row"
          initial={reduceMotion ? { opacity: 0 } : { opacity: 0, height: 0 }}
          animate={
            reduceMotion ? { opacity: 1 } : { opacity: 1, height: "auto" }
          }
          exit={reduceMotion ? { opacity: 0 } : { opacity: 0, height: 0 }}
          transition={{ duration: DURATION, ease: ease.emphasized }}
          // The pull towards the textarea belongs on the clipping box, not
          // inside it: a negative bottom margin on the row would shrink this
          // wrapper's auto height by the same amount and crop the chips.
          className={cn("w-full overflow-hidden", stacked && "-mb-1.5")}
        >
          <div
            className={cn(
              "flex w-full flex-wrap gap-2 px-3 pt-2 pb-2",
              stacked && "gap-1.5 p-0",
            )}
          >
            <AnimatePresence initial={false} mode="popLayout">
              {attachments.map((attachment, index) => {
                const name = attachmentName(attachment);
                const isFolder = attachment.kind === "folder";
                const mimeType =
                  attachment.kind === "local"
                    ? attachment.file.type
                    : attachment.kind === "workspace"
                      ? attachment.mimeType
                      : "";
                const chipIcon = (
                  <Icon
                    icon={isFolder ? Folder01Icon : getFileTypeIcon(mimeType)}
                    tone={stacked ? "subtle" : "primary"}
                    className="h-3.5 w-3.5 shrink-0"
                  />
                );
                const count = isFolder
                  ? folderSummary(
                      attachment.fileCount,
                      attachment.subfolderCount,
                    )
                  : null;
                // Workspace files are already stored — only local files show
                // the upload spinner while a send is in flight.
                const showSpinner = isUploading && attachment.kind === "local";
                const restOpacity = showSpinner ? 0.7 : 1;
                return (
                  <motion.span
                    key={attachmentKey(attachment)}
                    layout
                    initial={
                      reduceMotion
                        ? { opacity: 0 }
                        : { opacity: 0, scale: 0.95, filter: "blur(4px)" }
                    }
                    animate={
                      reduceMotion
                        ? { opacity: restOpacity }
                        : {
                            opacity: restOpacity,
                            scale: 1,
                            filter: "blur(0px)",
                          }
                    }
                    exit={
                      reduceMotion
                        ? { opacity: 0 }
                        : { opacity: 0, scale: 0.95, filter: "blur(4px)" }
                    }
                    transition={{ duration: DURATION, ease: ease.emphasized }}
                    style={{ willChange: "transform, opacity, filter" }}
                    aria-label={
                      isFolder ? `Folder: ${name}, ${count}` : undefined
                    }
                    className={cn(
                      "inline-flex items-center gap-1 rounded-pill bg-surface-hover px-3 py-1 text-body text-foreground-body",
                      stacked &&
                        "gap-1.5 border border-border-base bg-surface py-0.5 pr-1.5 pl-2 text-caption text-foreground-strong shadow-sm",
                    )}
                  >
                    {isPreviewableImage(mimeType) ? (
                      <ChipThumbnail
                        attachment={attachment}
                        stacked={stacked}
                        fallback={chipIcon}
                      />
                    ) : (
                      chipIcon
                    )}
                    <span className="max-w-[160px] min-w-0">
                      <OverflowText
                        value={name}
                        inherit
                        overflow="middle"
                        portalTooltip
                      />
                    </span>
                    {count ? (
                      <span className="shrink-0 text-foreground-tertiary">
                        · {count}
                      </span>
                    ) : null}
                    {showSpinner ? (
                      <Icon
                        icon={Loading03Icon}
                        spin
                        tone="subtle"
                        className="ml-0.5 h-3 w-3"
                      />
                    ) : (
                      <button
                        type="button"
                        aria-label={
                          isFolder ? `Remove folder ${name}` : `Remove ${name}`
                        }
                        onClick={() => onRemove(index)}
                        className={cn(
                          "ml-0.5 rounded-pill p-0.5 text-foreground-subtle transition-colors hover:bg-surface-active hover:text-foreground-secondary",
                          stacked &&
                            "hover:bg-surface-hover hover:text-foreground-strong",
                        )}
                      >
                        <Icon icon={Cancel01Icon} className="h-3 w-3" />
                      </button>
                    )}
                  </motion.span>
                );
              })}
            </AnimatePresence>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
