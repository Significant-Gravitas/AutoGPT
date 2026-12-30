import { Tick02Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { ApprovalFields } from "@/components/organisms/ApprovalFields/ApprovalFields";
import { cn } from "@/lib/utils";
import { useContext } from "react";
import { ChatCopyContext } from "../ChatMessagesContainer/ChatCopyContext";
import { approvalCardId } from "../ApprovalQueue/helpers";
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
  stopped: {
    text: "Stopped",
    className: "bg-surface-hover text-foreground-tertiary",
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

// What became of a held call, naming who its answer went to (the chat's own
// Expert with tasks on, else Otto); with no name, the line names no one.
const DETAIL: Record<
  Exclude<HeldState, "approved" | "stopped">,
  (who: string | null) => string
> = {
  waiting: (who) =>
    who
      ? `Nothing has run yet. ${who} carried on without it.`
      : "Nothing has run yet.",
  rejected: (who) =>
    who
      ? `You rejected this, so it didn't run. ${who} was told.`
      : "You rejected this, so it didn't run.",
  expired: (who) =>
    `Approved, but it didn't run within an hour, so the approval lapsed. ${
      who ? `Ask ${who} to try again.` : "Ask again if it's still needed."
    }`,
  unknown: () =>
    "It may have run, but its result was lost. Check before relying on it.",
  closed: (who) =>
    `It couldn't be carried out, so nothing ran. ${
      who
        ? `Ask ${who} to try again if it's still needed.`
        : "Ask again if it's still needed."
    }`,
  "not-run": (who) =>
    who
      ? `${who} couldn't open an approval for this, so nothing ran.`
      : "No approval could be opened for this, so nothing ran.",
};

function wantIt(who: string | null) {
  return who
    ? `Nothing ran. If you do want it, tell ${who}.`
    : "Nothing ran. If you do want it, ask again.";
}

function stoppedLine(who: string | null) {
  return `The automatic check stopped this, so nothing ran. ${
    who ? `If you do want it, tell ${who}.` : "If you do want it, ask again."
  }`;
}

// By the server's code (backend/copilot/stopped_call.py).
const STOPPED_DETAIL = new Map<string, (who: string | null) => string>([
  [
    "against_word",
    (who) =>
      `The automatic check stopped this because it goes against what you asked for. ${wantIt(who)}`,
  ],
  [
    "own_idea",
    (who) =>
      `The automatic check stopped this because you didn't ask for it and it would be hard to undo. ${wantIt(who)}`,
  ],
  [
    "check_refused",
    (who) => `The automatic check wouldn't pass this. ${wantIt(who)}`,
  ],
  [
    "refused_again",
    (who) => `The automatic check had already stopped this. ${wantIt(who)}`,
  ],
]);

const READ_DETAIL: Partial<Record<HeldState, (who: string | null) => string>> =
  {
    waiting: (who) =>
      who
        ? `Nothing from it has reached ${who} yet. ${who} carried on without it.`
        : "Nothing from it has been passed on yet.",
    rejected: (who) =>
      who
        ? `You kept this out, so ${who} never saw it.`
        : "You kept this out, so it was never passed on.",
    unknown: (who) =>
      `It isn't clear whether this ${
        who ? `reached ${who}` : "was passed on"
      }. Check before relying on it.`,
  };

// Who the answer went to: the chat's own Expert with tasks on, else Otto.
function detailOf(
  held: HeldRowInfo,
  state: Exclude<HeldState, "approved">,
  who: string | null,
) {
  if (state === "stopped")
    return (STOPPED_DETAIL.get(held.stopped ?? "") ?? stoppedLine)(who);
  return ((held.read && READ_DETAIL[state]) || DETAIL[state])(who);
}

interface HeldCallDetailProps {
  held: HeldRowInfo;
  showArgs?: boolean;
}

export function HeldCallDetail({ held, showArgs = true }: HeldCallDetailProps) {
  const { answerer } = useContext(ChatCopyContext);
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
        <p>{detailOf(held, held.state, answerer)}</p>
      )}
      {card && (
        <div className="w-full py-1">
          <ApprovalFields
            fields={card.fields}
            values={card.args}
            clipped={card.clipped}
            shown={card.shown}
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
