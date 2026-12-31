"use client";

import type { ReactNode } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { PlanNote } from "@/app/(platform)/components/PlanLine/PlanNote";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { cn } from "@/lib/utils";
import {
  type ApprovalItem,
  type ChatRule,
  type RuleScope,
  approveLabel,
  isBare,
  isHeldRead,
  reasonLine,
  ruleSubjectName,
} from "../../helpers";
import { ApprovalHeadline } from "../ApprovalHeadline";
import { ApproveSplitButton } from "./ApproveSplitButton";
import { CallDetails } from "./CallDetails";
import { CardReason } from "./CardReason";
import { ChangePreview } from "./ChangePreview";
import { HeldPassage } from "./HeldPassage";
import { MoneyBlock } from "./MoneyBlock";

export type CardStatus = "idle" | "approving" | "rejecting";

interface Props {
  item: ApprovalItem;
  status: CardStatus;
  failed: boolean;
  expertName: string | null;
  onApprove: (rule?: ChatRule, scope?: RuleScope) => void;
  onReject: () => void;
  // Why it can't be answered now; both answers are then off.
  offReason?: string | null;
  // The line under them that says so, where the page has none.
  planNote?: string | null;
  // Outside the chat: why a mode-held call asks.
  note?: string | null;
  // Home's dialog pins them in its own footer.
  hideActions?: boolean;
}

export function ApprovalCard({
  item,
  status,
  failed,
  expertName,
  onApprove,
  onReject,
  offReason = null,
  planNote = null,
  note = null,
  hideActions = false,
}: Props) {
  const reason = reasonLine(item) ?? note;
  const read = isHeldRead(item);
  const busy = status !== "idle";

  const actions = hideActions ? null : (
    <ApprovalActions
      item={item}
      status={status}
      expertName={expertName}
      offReason={offReason}
      onApprove={onApprove}
      onReject={onReject}
    />
  );
  const waits = planNote && actions ? <PlanNote>{planNote}</PlanNote> : null;

  // Nothing to read beyond the headline: the card is one row, as a list line is.
  if (isBare(item) && !failed && !reason) {
    return (
      <article aria-busy={busy} className="flex flex-col gap-2 px-4 py-3">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:gap-3">
          <div className="min-w-0 flex-1">
            <ApprovalHeadline item={item} />
          </div>
          {actions}
        </div>
        {waits}
      </article>
    );
  }

  return (
    <article aria-busy={busy} className="flex flex-col gap-2 px-4 py-3">
      <ApprovalHeadline item={item} />
      <div
        // oxlint-disable-next-line design-system/no-arbitrary-values -- aligns the body with the headline text after its 38px icon column
        className="flex flex-col gap-3 sm:pl-[38px]"
      >
        {failed && (
          <p role="alert" className="text-body text-error-foreground">
            Couldn&apos;t send your answer. Nothing ran. Try again.
          </p>
        )}
        {reason && <CardReason reason={reason} details={item.details} />}
        {item.spend && <MoneyBlock spend={item.spend} />}
        {item.preview && <ChangePreview tables={item.preview.tables} />}
        {read ? (
          item.passage && <HeldPassage passage={item.passage} />
        ) : (
          <CallDetails item={item} />
        )}
        {actions}
        {waits}
      </div>
    </article>
  );
}

// The button fills its half of the row on a phone, as without the frame.
const FILLED = "min-w-0 [&>*]:flex-1";

interface ActionsProps {
  item: ApprovalItem;
  status: CardStatus;
  expertName: string | null;
  offReason: string | null;
  onApprove: (rule?: ChatRule, scope?: RuleScope) => void;
  onReject: () => void;
  aside?: ReactNode;
}

export function ApprovalActions({
  item,
  status,
  expertName,
  offReason,
  onApprove,
  onReject,
  aside = null,
}: ActionsProps) {
  const read = isHeldRead(item);
  const isOff = status !== "idle" || offReason !== null;
  return (
    <div
      className={cn(
        "gap-2 sm:flex sm:shrink-0 sm:flex-wrap",
        // Half a phone's width would cut the longer label short.
        item.approveCoversChat ? "flex flex-wrap" : "grid grid-cols-2",
      )}
    >
      <ReadOnlyReasonTooltip reason={offReason} className={FILLED}>
        <ApproveSplitButton
          label={read ? `Release to ${item.reader}` : approveLabel(item)}
          subjectName={ruleSubjectName(item.subject)}
          expertName={expertName}
          rules={read || item.spend ? [] : item.chatRulesAllowed}
          loading={status === "approving"}
          disabled={isOff}
          onApprove={onApprove}
        />
      </ReadOnlyReasonTooltip>
      <ReadOnlyReasonTooltip reason={offReason} className={FILLED}>
        <Button
          size="small"
          variant="secondary"
          className="min-w-0"
          loading={status === "rejecting"}
          disabled={isOff}
          onClick={onReject}
        >
          {status === "rejecting"
            ? "Rejecting…"
            : read
              ? "Keep it out"
              : "Reject"}
        </Button>
      </ReadOnlyReasonTooltip>
      {aside && (
        <div className="col-span-2 flex justify-end sm:ml-auto sm:self-center">
          {aside}
        </div>
      )}
    </div>
  );
}
