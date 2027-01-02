"use client";

import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { useEffect, useRef, useState } from "react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import { useCopilotUIStore } from "../../store";
import { ACCORDION_PANEL, accordionState, PANEL_REVEAL } from "./accordion";
import type { ChainRow } from "./helpers";
import { ProviderIcon, RowIcon } from "./RowIcon";
import { useSubSessionEffectiveStatus } from "./SubSessionLive";
import { StepClock } from "./StepClock";
import { SwapText } from "./SwapText";
import { HeldTag } from "./HeldCallRowParts";
import { HoverFullText } from "./HoverFullText";
import { heldShowsOwnCall } from "./heldRow";
import { hidesOutputFromReplay } from "./replayPrivacy";
import { getCatalogLabel } from "./toolCatalog";
import { useChatExpertsLabels } from "@/app/(platform)/copilot/useChatExpertsLabels";
import { ToolResult } from "./ToolResult";
import { ToolStatusBadge } from "./ToolStatusBadge";

interface ReasoningStreamProps {
  text: string;
  live: boolean;
}

function ReasoningStream({ text, live }: ReasoningStreamProps) {
  const viewportRef = useRef<HTMLDivElement>(null);

  // Auto-scroll pinned to the newest line while thinking streams.
  useEffect(() => {
    const el = viewportRef.current;
    if (live && el) el.scrollTop = el.scrollHeight;
  }, [text, live]);

  return (
    <div
      ref={viewportRef}
      className={cn(
        "text-body-sm leading-5 text-foreground-subtle",
        live
          ? "max-h-24 overflow-hidden [mask-image:linear-gradient(to_bottom,transparent_0,black_16px,black_100%)]"
          : "scrollbar-none max-h-64 overflow-y-auto",
      )}
    >
      <p className="whitespace-pre-wrap">{text}</p>
    </div>
  );
}

interface Props {
  row: ChainRow;
  isLast: boolean;
  readOnly?: boolean;
  /** The user opened this row and hasn't closed it. The collapsed chain can
   *  unmount a row and show it again later, so it mounts open. */
  userOpened?: boolean;
  /** The user opened or closed the row. A row opening itself (an action, a
   *  browser step, a live teammate) is not reported. */
  onToggle?: (open: boolean) => void;
}

const SUB_SESSION_TOOLS = new Set([
  "run_sub_session",
  "delegate_to_expert",
  "handoff_to_expert",
  "get_sub_session_result",
]);

function isLiveSubSessionRow(row: ChainRow): boolean {
  if (!row.tool || !SUB_SESSION_TOOLS.has(row.tool)) return false;
  // A blocking delegate has no output while the teammate works — that IS
  // the live window, covered by the pending card built from the input.
  // Result polls render no pending card (see ToolResult), so an outputless
  // poll row has nothing to open.
  if (row.output === undefined)
    return row.state === "running" && row.tool !== "get_sub_session_result";
  if (!row.output || typeof row.output !== "object") return false;
  const status = (row.output as { status?: unknown }).status;
  return (
    typeof status === "string" &&
    ["running", "queued"].includes(status.toLowerCase())
  );
}

/** Whether the row has a card to open. A row without one has no toggle, so
 *  nothing can close it. */
export function rowHasContent(row: ChainRow): boolean {
  if (row.category === "reasoning") return !!row.reasoningText;
  return (
    !row.supersededSubSession &&
    ((row.output !== undefined && row.output !== "" && !row.emptyResult) ||
      isLiveSubSessionRow(row) ||
      !!row.held?.card ||
      heldShowsOwnCall(row))
  );
}

export function ChainRowView({
  row,
  isLast,
  readOnly = false,
  userOpened = false,
  onToggle,
}: Props) {
  const labels = useChatExpertsLabels();
  const [open, setOpen] = useState(row.requiresAction === true || userOpened);
  const isReasoning = row.category === "reasoning";
  const artifactPanelOpen = useCopilotUIStore((s) => s.artifactPanel.isOpen);

  // What the row needs from the user is only known once the output lands, so
  // a live row mounts closed and flips here — the user can still collapse it.
  useEffect(() => {
    if (row.requiresAction) setOpen(true);
  }, [row.requiresAction]);
  // Browser steps carry the page screenshots the artifact panel shows —
  // auto-expand them while the panel is open so the steps are visible
  // from the start.
  useEffect(() => {
    if (row.category === "browser" && artifactPanelOpen) setOpen(true);
  }, [row.category, artifactPanelOpen]);
  // A delegated run's card is the live view of the teammate working —
  // surface it without a click while the sub-session is still going.
  const liveSubSession = isLiveSubSessionRow(row) && !row.supersededSubSession;
  useEffect(() => {
    if (liveSubSession) setOpen(true);
  }, [liveSubSession]);
  // A delegate output frozen at "running" got its done-state label
  // ("Teammate handled:") while the teammate is in fact still working —
  // keep the running label + shimmer until the polled session goes idle.
  const output =
    row.output && typeof row.output === "object"
      ? (row.output as Record<string, unknown>)
      : null;
  const isSubTool = !!row.tool && SUB_SESSION_TOOLS.has(row.tool);
  const backgroundTaskId =
    isSubTool && typeof output?.background_task_id === "string"
      ? output.background_task_id
      : undefined;
  const effectiveStatus = useSubSessionEffectiveStatus(
    isSubTool && typeof output?.sub_session_id === "string"
      ? output.sub_session_id
      : null,
    isSubTool && typeof output?.status === "string" ? output.status : null,
    !!backgroundTaskId,
    backgroundTaskId,
  );
  // "unknown" means the poll died, not that the teammate finished — the row
  // only has a running label and a done label, and claiming a result landed
  // is the worse of the two guesses. It also keeps this row consistent with
  // the card below it, whose poll caps on its own mount clock.
  const stillWorking =
    isSubTool &&
    row.state === "done" &&
    ["running", "queued", "unknown"].includes(
      effectiveStatus?.toLowerCase() ?? "",
    );
  const liveReasoning =
    isReasoning && row.state === "running" && !!row.reasoningText;
  const hasContent = rowHasContent(row);
  const showContent = liveReasoning || (open && hasContent);
  const runningLabel =
    stillWorking && row.tool
      ? getCatalogLabel(row.tool, row.input, "running", { labels })
      : null;
  const label = stillWorking ? (runningLabel?.text ?? row.text) : row.text;
  const hoverText = stillWorking
    ? (runningLabel?.fullText ?? label)
    : (row.fullText ?? label);
  const rowText = (
    <HoverFullText
      text={hoverText}
      alwaysCut={
        stillWorking
          ? runningLabel?.fullText !== undefined
          : row.fullText !== undefined
      }
    >
      <SwapText
        text={label}
        shimmer={row.state === "running" || stillWorking}
        className={cn(
          "max-w-full text-body transition-colors duration-300",
          row.state === "error"
            ? "text-error"
            : row.held &&
                row.held.state !== "approved" &&
                row.held.state !== "waiting"
              ? "text-foreground-subtle"
              : "text-foreground-secondary",
        )}
      />
    </HoverFullText>
  );
  const heldTag = row.held ? (
    <HeldTag state={row.held.state} read={row.held.read} />
  ) : null;
  const stepClock =
    row.state === "running" &&
    !isReasoning &&
    !liveSubSession &&
    row.held?.state !== "waiting" ? (
      <StepClock stepKey={row.key} />
    ) : null;

  function handleToggle() {
    // The click asks for the opposite of what is shown. A live reasoning row
    // shows its text whatever `open` says, so toggling `open` there would
    // open, and keep, the row the user meant to close.
    const next = !showContent;
    setOpen(next);
    onToggle?.(next);
  }

  return (
    <div className="flex items-stretch gap-2.5">
      <div className="flex w-7 flex-col items-center">
        <div
          className={cn(
            "relative flex size-7 shrink-0 items-center justify-center rounded-full transition-colors duration-300",
            row.state === "error" ? "bg-error-surface" : "bg-surface-hover",
          )}
        >
          <ToolStatusBadge state={row.state} label={row.text}>
            {row.state !== "error" && row.providerIconSrc ? (
              <ProviderIcon src={row.providerIconSrc} row={row} />
            ) : (
              <RowIcon row={row} />
            )}
          </ToolStatusBadge>
        </div>
        {!isLast && (
          <div className="w-px flex-1 origin-top animate-grow-line bg-surface-active motion-reduce:animate-none" />
        )}
      </div>
      <div className={cn("min-w-0 flex-1", isLast ? "pb-0" : "pb-3")}>
        {hasContent ? (
          <button
            type="button"
            onClick={handleToggle}
            aria-expanded={showContent}
            className="group/row flex h-7 min-w-0 items-center gap-1.5"
          >
            {rowText}
            {heldTag}
            {stepClock}
            {!liveReasoning && (
              <Icon
                icon={ArrowDown01Icon}
                size={10}
                tone="disabled"
                motion="transform"
                className={cn(
                  "shrink-0 group-hover/row:text-foreground-tertiary",
                  open && "rotate-180",
                )}
              />
            )}
          </button>
        ) : (
          <div className="flex h-7 items-center gap-1.5">
            {rowText}
            {heldTag}
            {stepClock}
          </div>
        )}
        {row.detail && (
          <p className="animate-fade-in truncate text-caption text-error motion-reduce:animate-none">
            {row.detail}
          </p>
        )}
        <div className={ACCORDION_PANEL + " " + accordionState(showContent)}>
          <div
            aria-hidden={!showContent}
            inert={!showContent || undefined}
            className="min-h-0 overflow-hidden"
          >
            <div
              className={cn(
                "px-px pt-1.5 pb-px",
                showContent && PANEL_REVEAL,
                hidesOutputFromReplay(row) && HIDDEN_FROM_REPLAY,
              )}
            >
              {isReasoning ? (
                <ReasoningStream
                  text={row.reasoningText ?? ""}
                  live={liveReasoning}
                />
              ) : (
                <ToolResult row={row} readOnly={readOnly} />
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
