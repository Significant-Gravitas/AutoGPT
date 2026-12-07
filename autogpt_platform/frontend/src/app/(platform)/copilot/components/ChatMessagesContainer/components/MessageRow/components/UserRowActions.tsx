import { MessageActions } from "@/components/organisms/Message/Message";
import { UserMessageToolbar } from "./UserMessageToolbar";
import { QueueBadge } from "../../QueueBadge";

interface Props {
  showQueueBadge: boolean;
  showCopy: boolean;
  createdAt?: string;
  copyText: string;
  sessionID?: string | null;
  readOnly?: boolean;
}

/** Around a user bubble: its actions float over the top-right corner while
 *  the row is hovered, and the time it was sent sits under it. */
export function UserRowActions({
  showQueueBadge,
  showCopy,
  createdAt,
  copyText,
  sessionID,
  readOnly = false,
}: Props) {
  const parsed = createdAt ? new Date(createdAt) : null;
  const date = parsed && !Number.isNaN(parsed.getTime()) ? parsed : null;
  return (
    <>
      {showQueueBadge && (
        <MessageActions
          className="mt-1 items-center justify-end gap-1.5"
          data-testid="queue-status-row"
        >
          <QueueBadge sessionID={sessionID ?? null} />
        </MessageActions>
      )}
      {showCopy && (
        // A device that cannot hover keeps the actions in the flow instead.
        <div className="absolute -top-6 right-2 z-raised flex items-center gap-px rounded-lg border border-border-base bg-surface p-px opacity-0 shadow-md transition-opacity duration-fast ease-out group-focus-within:opacity-100 group-hover:opacity-100 [@media(hover:none)]:static [@media(hover:none)]:self-end [@media(hover:none)]:border-transparent [@media(hover:none)]:bg-transparent [@media(hover:none)]:opacity-100 [@media(hover:none)]:shadow-none">
          <UserMessageToolbar
            text={copyText}
            sessionID={sessionID ?? null}
            readOnly={readOnly}
          />
        </div>
      )}
      {date && (
        <time
          dateTime={date.toISOString()}
          title={date.toLocaleString(undefined, {
            dateStyle: "medium",
            timeStyle: "short",
          })}
          className="-mt-0.5 self-end text-caption leading-4 text-foreground-tertiary tabular-nums"
        >
          {date.toLocaleTimeString(undefined, { timeStyle: "short" })}
        </time>
      )}
    </>
  );
}
