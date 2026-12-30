import {
  AlertCircleIcon,
  CoinsDollarIcon,
  MessageQuestionIcon,
  PauseIcon,
  Settings02Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { QueryKey } from "@tanstack/react-query";
import { useState } from "react";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { attentionReason } from "@/app/(platform)/copilot/components/ApprovalQueue/helpers";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { AttentionRowActions } from "./AttentionRowActions";
import { HeldPassageQuote } from "./HeldPassageQuote";

interface Props {
  item: HomeAttentionItem;
  isProcessing: boolean;
  onDecision: (item: HomeAttentionItem, approved: boolean) => void;
  /** Secondary where another button holds the screen's primary. */
  approveVariant?: "primary" | "secondary";
  /** The list a team expert's row reads again once seen to. */
  refreshKey?: QueryKey;
}

const ICONS: Record<HomeAttentionItem["kind"], IconSvgElement> = {
  approval: AlertCircleIcon,
  setup: Settings02Icon,
  paused: PauseIcon,
  credits: CoinsDollarIcon,
  question: MessageQuestionIcon,
};

export function AttentionRow({
  item,
  isProcessing,
  onDecision,
  approveVariant,
  refreshKey,
}: Props) {
  const [confirmDecline, setConfirmDecline] = useState(false);
  const reason = attentionReason(item.review);

  function handleDecline() {
    if (!confirmDecline) {
      setConfirmDecline(true);
      return;
    }
    setConfirmDecline(false);
    onDecision(item, false);
  }

  return (
    <article className="flex flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center">
      <div className="flex min-w-0 flex-1 items-center gap-3">
        {item.expert ? (
          <ExpertAvatar
            name={item.expert.name}
            avatarUrl={item.expert.avatar_url}
            size={48}
          />
        ) : (
          <span className="flex size-12 shrink-0 items-center justify-center rounded-xl bg-surface-hover text-foreground-tertiary">
            <Icon icon={ICONS[item.kind]} size={22} aria-hidden="true" />
          </span>
        )}
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <Text
              variant="body"
              weight="medium"
              tone="primary"
              className="text-pretty"
            >
              <AttentionTitle item={item} />
            </Text>
            {item.priority === "high" ? (
              <span className="rounded bg-warning-surface px-1.5 py-px ring-1 ring-warning-foreground/10 ring-inset">
                <Text
                  variant="small"
                  weight="medium"
                  tone="warning"
                  as="span"
                  className="block"
                >
                  Waiting
                </Text>
              </span>
            ) : null}
          </div>
          <Text
            variant="body"
            tone="secondary"
            className="text-pretty break-words"
          >
            {reason?.line ?? item.description}
          </Text>
          {reason?.passage ? (
            <HeldPassageQuote passage={reason.passage} />
          ) : null}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1.5 self-end sm:self-center">
        <AttentionRowActions
          item={item}
          isProcessing={isProcessing}
          confirmDecline={confirmDecline}
          onApprove={() => onDecision(item, true)}
          onDecline={handleDecline}
          onDeclineBlur={() => setConfirmDecline(false)}
          approveVariant={approveVariant}
          refreshKey={refreshKey}
        />
      </div>
      <span className="sr-only" aria-live="polite">
        {confirmDecline ? `Press again to decline ${item.title}` : ""}
      </span>
    </article>
  );
}

// A held call's object is set in semibold, as on its card in the chat.
function AttentionTitle({ item }: { item: HomeAttentionItem }) {
  const headline = item.headline;
  if (!headline?.object) return <>{item.title}</>;
  return (
    <>
      {headline.ask}{" "}
      <b className="font-semibold" translate="no">
        {headline.object}
      </b>
    </>
  );
}
