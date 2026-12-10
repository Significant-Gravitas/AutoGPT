"use client";

import type { ReactNode } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { ApprovalFields } from "@/components/organisms/ApprovalFields/ApprovalFields";
import {
  type ApprovalItem,
  type ChatRule,
  type RuleScope,
  hiddenFieldKeys,
  isBare,
  isHeldRead,
  reasonLine,
  ruleSubjectName,
  takesNote,
} from "../../helpers";
import { ApprovalHeadline } from "../ApprovalHeadline";
import { ApprovalNoteField } from "./ApprovalNoteField";
import { ApproveSplitButton } from "./ApproveSplitButton";
import { ChangePreview } from "./ChangePreview";
import { HeldPassage } from "./HeldPassage";
import { MoneyBlock } from "./MoneyBlock";
import { useApprovalFields } from "./useApprovalFields";
import { useApprovalNote } from "./useApprovalNote";
import { Text } from "@/components/atoms/Text/Text";

export type CardStatus = "idle" | "approving" | "rejecting";

interface Props {
  item: ApprovalItem;
  status: CardStatus;
  failed: boolean;
  expertName: string | null;
  // `note`: what the person wrote with the answer, sent with it.
  onApprove: (rule?: ChatRule, scope?: RuleScope, note?: string) => void;
  onReject: (note?: string) => void;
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
  note = null,
  hideActions = false,
}: Props) {
  const fields = useApprovalFields(item);
  const reason = reasonLine(item) ?? note;
  const read = isHeldRead(item);
  const busy = status !== "idle";
  const answerNote = useApprovalNote();
  const noteable = !hideActions && takesNote(item);
  const reader = expertName ?? AUTOPILOT_NAME;

  const actions = hideActions ? null : (
    <ApprovalActions
      item={item}
      status={status}
      expertName={expertName}
      onApprove={(rule, scope) => onApprove(rule, scope, answerNote.value)}
      onReject={() => onReject(answerNote.value)}
      aside={
        noteable && !answerNote.open ? (
          <Button
            variant="link-quiet"
            size="inline-xs"
            tone="quiet"
            disabled={busy}
            onClick={answerNote.show}
          >
            Add a note
          </Button>
        ) : null
      }
    />
  );

  // Nothing to read beyond the headline: the card is one row, as a list line is.
  if (isBare(item) && !failed && !reason && !answerNote.open) {
    return (
      <article
        aria-busy={busy}
        className="flex flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center sm:gap-3"
      >
        <div className="min-w-0 flex-1">
          <ApprovalHeadline item={item} />
        </div>
        {actions}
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
        {reason && (
          <Text variant="body" leading="5" tone="muted" className="-mt-1">
            {reason}
          </Text>
        )}
        {item.spend && <MoneyBlock spend={item.spend} />}
        {item.preview && <ChangePreview tables={item.preview.tables} />}
        {read ? (
          item.passage && <HeldPassage passage={item.passage} />
        ) : (
          <ApprovalFields
            fields={fields.labels}
            values={fields.values}
            clipped={item.clipped}
            hiddenKeys={hiddenFieldKeys(item)}
            idsWhenAlone={!item.headline.object}
            references={item.blockId ? [] : item.references}
            referenceTotals={item.referenceTotals}
          />
        )}
        {answerNote.open && (
          <ApprovalNoteField
            id={`approval-note-${item.reviewId}`}
            reader={reader}
            value={answerNote.text}
            disabled={busy}
            onChange={answerNote.setText}
            onClose={answerNote.close}
          />
        )}
        {actions}
      </div>
    </article>
  );
}

interface ActionsProps {
  item: ApprovalItem;
  status: CardStatus;
  expertName: string | null;
  onApprove: (rule?: ChatRule, scope?: RuleScope) => void;
  onReject: () => void;
  aside?: ReactNode;
}

export function ApprovalActions({
  item,
  status,
  expertName,
  onApprove,
  onReject,
  aside = null,
}: ActionsProps) {
  const read = isHeldRead(item);
  const busy = status !== "idle";
  return (
    <div className="grid grid-cols-2 gap-2 sm:flex sm:shrink-0 sm:flex-wrap">
      <ApproveSplitButton
        label={read ? `Release to ${item.reader}` : "Approve"}
        subjectName={ruleSubjectName(item.subject)}
        expertName={expertName}
        rules={read || item.spend ? [] : item.chatRulesAllowed}
        loading={status === "approving"}
        disabled={busy}
        onApprove={onApprove}
      />
      <Button
        size="small"
        variant="secondary"
        className="min-w-0"
        loading={status === "rejecting"}
        disabled={busy}
        onClick={onReject}
      >
        {status === "rejecting"
          ? "Rejecting…"
          : read
            ? "Keep it out"
            : "Reject"}
      </Button>
      {aside && (
        <div className="col-span-2 flex justify-end sm:ml-auto sm:self-center">
          {aside}
        </div>
      )}
    </div>
  );
}
