import { Tick02Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { ApprovalFields } from "@/components/organisms/ApprovalFields/ApprovalFields";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { cn } from "@/lib/utils";
import { useContext } from "react";
import { approvalCardId } from "../ApprovalQueue/helpers";
import { CopilotChatActionsContext } from "../CopilotChatActionsProvider/useCopilotChatActions";
import type { HeldRowInfo, HeldState } from "./heldRow";

const TAGS: Record<HeldState, { text: string; className: string }> = {
  waiting: {
    text: "Waiting for you",
    className: "bg-warning-surface text-warning-foreground",
  },
  approved: {
    text: "Approved",
    className: "bg-surface-hover text-foreground-tertiary",
  },
  rejected: {
    text: "Rejected",
    className: "bg-surface-hover text-foreground-tertiary",
  },
  expired: {
    text: "Expired",
    className: "bg-surface-hover text-foreground-tertiary",
  },
  closed: {
    text: "Not run",
    className: "bg-surface-hover text-foreground-tertiary",
  },
  unknown: {
    text: "Unclear",
    className: "bg-warning-surface text-warning-foreground",
  },
  "not-run": {
    text: "Not run",
    className: "bg-error-surface text-error-foreground",
  },
};

// A held read is released or kept out, not approved or rejected.
const READ_TAGS: Partial<Record<HeldState, string>> = {
  waiting: "Held",
  approved: "Released",
  rejected: "Kept out",
};

export function HeldTag({ state, read }: { state: HeldState; read?: boolean }) {
  const tag = TAGS[state];
  const text = (read && READ_TAGS[state]) || tag.text;
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center gap-1 rounded-md px-1.5 py-px text-caption font-medium",
        tag.className,
      )}
    >
      {state === "approved" && <Icon icon={Tick02Icon} size={11} aria-hidden />}
      {text}
    </span>
  );
}

// `who` called the tool: the chat's Expert, or Otto.
function stateDetail(
  who: string,
): Record<Exclude<HeldState, "approved">, string> {
  return {
    waiting: `Nothing has run yet. ${who} carried on without it.`,
    rejected: `You rejected this, so it didn't run. ${who} was told.`,
    expired: `Approved, but it didn't run within an hour, so the approval lapsed. Ask ${who} to try again.`,
    unknown: `It may have run, but its result was lost. Check before relying on it.`,
    closed: `It couldn't be carried out, so nothing ran. Ask ${who} to try again if it's still needed.`,
    "not-run": `${who} couldn't open an approval for this, so nothing ran.`,
  };
}

function readDetail(who: string): Partial<Record<HeldState, string>> {
  return {
    waiting: `Nothing from it has reached ${who} yet. ${who} carried on without it.`,
    rejected: `You kept this out, so ${who} never saw it.`,
    unknown: `It isn't clear whether this reached ${who}. Check before relying on it.`,
  };
}

interface HeldCallDetailProps {
  held: HeldRowInfo;
  showArgs?: boolean;
}

export function HeldCallDetail({ held, showArgs = true }: HeldCallDetailProps) {
  // Absent where the row is drawn outside a chat.
  const who =
    useContext(CopilotChatActionsContext)?.assistantName ?? AUTOPILOT_NAME;
  const card = showArgs ? held.card : undefined;
  if (held.state === "approved" && !card) return null;
  const reviewId = held.reviewId;
  function goToApproval() {
    if (!reviewId) return;
    const el = document.getElementById(approvalCardId(reviewId));
    el?.scrollIntoView?.({ block: "center", behavior: "smooth" });
    el?.focus({ preventScroll: true });
  }
  return (
    <div className="flex flex-col items-start gap-1 rounded-lg border border-border-base px-3 py-2 text-body text-foreground-secondary">
      {held.state !== "approved" && (
        <p>
          {(held.read && readDetail(who)[held.state]) ||
            stateDetail(who)[held.state]}
        </p>
      )}
      {card && (
        <div className="w-full py-1">
          <ApprovalFields
            fields={card.fields}
            values={card.args}
            clipped={card.clipped}
            idsWhenAlone
          />
        </div>
      )}
      {held.state === "waiting" && reviewId && (
        <Button variant="link" size="inline" onClick={goToApproval}>
          Go to the approval
        </Button>
      )}
    </div>
  );
}
