"use client";

import { Button } from "@/components/atoms/Button/Button";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { cn } from "@/lib/utils";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { useDraftRecoveryPopup } from "./useDraftRecoveryPopup";
import { Text } from "@/components/atoms/Text/Text";
import { AnimatePresence, motion } from "framer-motion";
import { DraftDiff } from "@/lib/dexie/draft-utils";
import { Cancel01Icon, HistoryIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { duration } from "@/components/styles/motion";

interface DraftRecoveryPopupProps {
  isInitialLoadComplete: boolean;
}

function formatDiffSummary(diff: DraftDiff | null): string {
  if (!diff) return "";

  const parts: string[] = [];

  // Node changes
  const nodeChanges: string[] = [];
  if (diff.nodes.added > 0) nodeChanges.push(`+${diff.nodes.added}`);
  if (diff.nodes.removed > 0) nodeChanges.push(`-${diff.nodes.removed}`);
  if (diff.nodes.modified > 0) nodeChanges.push(`~${diff.nodes.modified}`);

  if (nodeChanges.length > 0) {
    parts.push(
      `${nodeChanges.join("/")} block${diff.nodes.added + diff.nodes.removed + diff.nodes.modified !== 1 ? "s" : ""}`,
    );
  }

  // Edge changes
  const edgeChanges: string[] = [];
  if (diff.edges.added > 0) edgeChanges.push(`+${diff.edges.added}`);
  if (diff.edges.removed > 0) edgeChanges.push(`-${diff.edges.removed}`);
  if (diff.edges.modified > 0) edgeChanges.push(`~${diff.edges.modified}`);

  if (edgeChanges.length > 0) {
    parts.push(
      `${edgeChanges.join("/")} connection${diff.edges.added + diff.edges.removed + diff.edges.modified !== 1 ? "s" : ""}`,
    );
  }

  return parts.join(", ");
}

export function DraftRecoveryPopup({
  isInitialLoadComplete,
}: DraftRecoveryPopupProps) {
  const {
    isOpen,
    popupRef,
    nodeCount,
    edgeCount,
    diff,
    isFromEarlierVersion,
    savedAt,
    onLoad,
    onDiscard,
  } = useDraftRecoveryPopup(isInitialLoadComplete);

  const diffSummary = formatDiffSummary(diff);

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          ref={popupRef}
          className={cn("absolute top-4 left-1/2 z-overlay")}
          initial={{
            opacity: 0,
            x: "-50%",
            y: "-150%",
            scale: 0.5,
            filter: "blur(20px)",
          }}
          animate={{
            opacity: 1,
            x: "-50%",
            y: "0%",
            scale: 1,
            filter: "blur(0px)",
          }}
          exit={{
            opacity: 0,
            y: "-150%",
            scale: 0.5,
            filter: "blur(20px)",
            transition: {
              duration: duration.slower,
              type: "spring",
              bounce: 0.2,
            },
          }}
          transition={{ duration: duration.base, type: "spring", bounce: 0.2 }}
        >
          <div
            className={cn(
              "flex items-center gap-3 rounded-xlarge border border-warning-border bg-warning-surface px-4 py-3 shadow-lg",
            )}
          >
            <div className="flex items-center gap-2 text-warning-foreground">
              <Icon icon={HistoryIcon} className="h-5 w-5" />
            </div>

            <div className="flex flex-col">
              <Text variant="small" weight="medium" tone="warning">
                Unsaved changes found
              </Text>
              <Text variant="small" tone="warning">
                {diffSummary ||
                  `${nodeCount} block${nodeCount !== 1 ? "s" : ""}, ${edgeCount} connection${edgeCount !== 1 ? "s" : ""}`}{" "}
                • <RelativeTime date={savedAt} variant="short" />
              </Text>
              {isFromEarlierVersion && (
                <Text variant="small" tone="warning">
                  Made on an earlier version. Saving them creates a new one.
                </Text>
              )}
            </div>

            <div className="ml-2 flex items-center gap-2">
              <Tooltip delayDuration={10}>
                <TooltipTrigger asChild>
                  <Button
                    variant="primary"
                    size="icon-sm"
                    shape="pill"
                    onClick={onLoad}
                    className="size-9"
                  >
                    <Icon icon={HistoryIcon} size={20} />
                    <span className="sr-only">Restore changes</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Restore changes</TooltipContent>
              </Tooltip>
              <Tooltip delayDuration={10}>
                <TooltipTrigger asChild>
                  <Button
                    variant="destructive"
                    size="icon-sm"
                    shape="pill"
                    withTooltip={false}
                    onClick={onDiscard}
                    aria-label="Discard changes"
                    className="size-9"
                  >
                    <Icon icon={Cancel01Icon} size={20} />
                    <span className="sr-only">Discard changes</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Discard changes</TooltipContent>
              </Tooltip>
            </div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
