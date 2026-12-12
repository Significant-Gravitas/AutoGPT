import { Cancel01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ApprovalNoteField } from "@/components/molecules/ApprovalNoteField/ApprovalNoteField";
import type { Tone } from "@/components/styles/tones";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import type { CardStatus } from "@/app/(platform)/copilot/components/ApprovalQueue/components/ApprovalCard/ApprovalCard";
import { HeadlineText } from "@/app/(platform)/copilot/components/ApprovalQueue/components/ApprovalHeadline";
import {
  type ApprovalItem,
  isHeldRead,
  modeLabel,
  reasonLine,
} from "@/app/(platform)/copilot/components/ApprovalQueue/helpers";
import { headlineButtonId, isInformed, shortAge } from "../helpers";
import { HeldAvatar } from "./HeldAvatar";
import { HeldPassageQuote } from "./HeldPassageQuote";

interface Props {
  item: HomeAttentionItem;
  approval: ApprovalItem;
  status: CardStatus;
  failed: boolean;
  avatarSize: number | null;
  onOpen: () => void;
  onDecide: (approved: boolean) => void;
  note: string;
  // None on a workflow step: from here, its answer reaches only the run.
  onNote?: (text: string) => void;
}

export function HeldCallRow({
  item,
  approval,
  status,
  failed,
  avatarSize,
  onOpen,
  onDecide,
  note,
  onNote,
}: Props) {
  const [confirmReject, setConfirmReject] = useState(false);
  const read = isHeldRead(approval);
  const reason = reasonLine(approval);
  const mode = approval.reasonKind === "mode" ? modeLabel(approval.mode) : null;
  const busy = status !== "idle";
  const who = item.expert?.name ?? AUTOPILOT_NAME;
  const approveLabel = read ? "Release" : "Approve";
  const rejectLabel = read ? "Keep it out" : "Reject";

  function handleReject() {
    if (!confirmReject) {
      setConfirmReject(true);
      return;
    }
    setConfirmReject(false);
    onDecide(false);
  }

  return (
    <article
      aria-busy={busy}
      className="flex flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center"
    >
      <div className="flex min-w-0 flex-1 items-start gap-3">
        {avatarSize ? <HeldAvatar item={item} size={avatarSize} /> : null}
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <button
              type="button"
              id={headlineButtonId(item.id)}
              aria-haspopup="dialog"
              onClick={onOpen}
              className="line-clamp-2 min-w-0 rounded-md text-left [overflow-wrap:anywhere] text-foreground-strong hover:opacity-80 focus-visible:ring-2 focus-visible:ring-border-strong focus-visible:outline-none"
            >
              <Text
                variant="body"
                weight="medium"
                as="span"
                className="text-pretty"
              >
                <HeadlineText item={approval} />
              </Text>
            </button>
            {approval.subject.irreversible && (
              <Tag tone="error-strong" className="bg-error-surface">
                Can&apos;t be undone
              </Tag>
            )}
            {mode && (
              <Tag tone="secondary" className="bg-surface-hover">
                {mode}
              </Tag>
            )}
            {item.priority === "high" && (
              <Tag
                tone="warning"
                className="bg-warning-surface ring-1 ring-warning-foreground/10 ring-inset"
              >
                Waiting
              </Tag>
            )}
          </div>
          {failed ? (
            <Text variant="body" role="alert" tone="error-strong">
              Couldn&apos;t send your answer. Nothing ran. Try again.
            </Text>
          ) : reason ? (
            <Text
              variant="body"
              tone="secondary"
              className="text-pretty break-words"
            >
              {reason}
            </Text>
          ) : null}
          {read && approval.passage ? (
            <HeldPassageQuote
              passage={approval.passage}
              clamp={!isInformed(approval)}
            />
          ) : null}
          {onNote && (
            <div className="mt-2">
              <ApprovalNoteField
                reader={who}
                value={note}
                disabled={busy}
                onChange={onNote}
              />
            </div>
          )}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1.5 self-end sm:self-center">
        {item.created_at ? (
          <Text
            variant="small"
            as="span"
            tone="secondary"
            tabular
            className="mr-1 hidden sm:inline"
          >
            <time dateTime={new Date(item.created_at).toISOString()}>
              {shortAge(item.created_at)}
            </time>
          </Text>
        ) : null}
        {isInformed(approval) ? (
          <Button
            variant="primary"
            size="icon-sm"
            shape="soft"
            leadingIcon={Tick02Icon}
            loading={status === "approving"}
            disabled={busy}
            aria-label={`${approveLabel}: ${item.title}`}
            onClick={() => onDecide(true)}
          />
        ) : (
          <Button
            variant="secondary"
            size="row"
            disabled={busy}
            aria-label={`Review: ${item.title}`}
            onClick={onOpen}
          >
            Review
          </Button>
        )}
        <Button
          variant={confirmReject ? "destructive" : "icon"}
          size="icon-sm"
          shape="soft"
          leadingIcon={Cancel01Icon}
          loading={status === "rejecting"}
          disabled={busy}
          aria-label={`${confirmReject ? `Confirm ${rejectLabel.toLowerCase()}` : rejectLabel}: ${item.title}`}
          onClick={handleReject}
          onBlur={() => setConfirmReject(false)}
        />
      </div>
      <span className="sr-only" aria-live="polite">
        {confirmReject
          ? `Press again to ${rejectLabel.toLowerCase()} ${item.title}. ${read ? approval.reader : who} will be told it didn't run.`
          : ""}
      </span>
    </article>
  );
}

function Tag({
  tone,
  className,
  children,
}: {
  tone: Tone;
  className: string;
  children: React.ReactNode;
}) {
  return (
    <span className={`shrink-0 rounded px-1.5 py-px ${className}`}>
      <Text
        variant="small"
        weight="medium"
        as="span"
        tone={tone}
        className="block"
      >
        {children}
      </Text>
    </span>
  );
}
