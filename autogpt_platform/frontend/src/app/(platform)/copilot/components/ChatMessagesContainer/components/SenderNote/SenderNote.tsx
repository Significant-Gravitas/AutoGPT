import type { ReactNode } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import {
  Message,
  MessageActions,
  MessageContent,
} from "@/components/organisms/Message/Message";
import type { SentFrom } from "../../../../sentFrom";
import { useExpertMap } from "../../../../useExpertMap";
import { CopyButton } from "../CopyButton";
import { UserMessageClamp } from "../UserMessageClamp";
import { senderNoteText } from "./helpers";

interface Props {
  messageID: string;
  sentFrom: SentFrom;
  compact: boolean;
  /** Empty when the row shows no footer. */
  copyText: string;
  attachments?: ReactNode;
  /** The message's visible parts. */
  children: ReactNode;
}

/** A message another chat sent (Otto's hand-over, a teammate's delegated
 *  work), shown as its sender's note rather than as the person's words. */
export function SenderNote({
  messageID,
  sentFrom,
  compact,
  copyText,
  attachments,
  children,
}: Props) {
  const { expertsById } = useExpertMap();
  const expert = sentFrom.expertId
    ? expertsById.get(sentFrom.expertId)
    : undefined;
  const { heading, openLabel, href } = senderNoteText(sentFrom, expert?.name);

  return (
    <Message from="assistant" data-message-id={messageID} entrance="rise">
      <MessageContent size={compact ? "compact" : "large"}>
        <div data-testid="sender-note" className="flex flex-col gap-2">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            {sentFrom.expertId ? (
              <ExpertAvatar
                name={expert?.name ?? sentFrom.expertName}
                avatarUrl={expert?.avatarUrl ?? null}
                size={20}
                frame="outline"
              />
            ) : (
              <AutopilotAvatar size={20} frame="outline" />
            )}
            <Text variant="small" tone="secondary" as="span">
              {heading}
            </Text>
            <Button
              as="NextLink"
              href={href}
              variant="link-quiet"
              size="inline-xs"
              tone="secondary"
            >
              {openLabel}
            </Button>
          </div>
          <div className="border-l-2 border-separator pl-3 text-foreground-body">
            <UserMessageClamp surface="page">{children}</UserMessageClamp>
          </div>
        </div>
      </MessageContent>
      {copyText.trim() && (
        <MessageActions reveal="hover" className="mt-1">
          <CopyButton text={copyText} />
        </MessageActions>
      )}
      {attachments}
    </Message>
  );
}
