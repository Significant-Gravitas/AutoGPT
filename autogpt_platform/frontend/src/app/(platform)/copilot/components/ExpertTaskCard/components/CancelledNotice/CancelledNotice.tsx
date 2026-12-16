import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  Cancel01Icon,
  UserSwitchIcon,
  ViewOffIcon,
} from "@hugeicons/core-free-icons";
import {
  cancelledLabel,
  type ExpertTaskCancelReason,
  type ExpertTaskMove,
} from "../../helpers";

interface Props {
  reason: ExpertTaskCancelReason;
  expertName: string;
  /** In another chat's pointer card, not the Expert's own chat. */
  elsewhere?: boolean;
  /** Who has it now, when it was given to someone else. */
  movedTo?: ExpertTaskMove | null;
  /** Track the chat again; offered once tracking stopped. */
  onTrack?: () => void;
  isTracking?: boolean;
}

const ICONS = {
  untracked: ViewOffIcon,
  reassigned: UserSwitchIcon,
  cancelled: Cancel01Icon,
} as const;

export function CancelledNotice({
  reason,
  expertName,
  elsewhere = false,
  movedTo,
  onTrack,
  isTracking,
}: Props) {
  const untracked = reason === "untracked";
  const moved = reason === "reassigned" ? movedTo : null;
  return (
    <div data-testid="expert-task-cancelled" className="flex flex-col gap-1">
      <div className="flex items-center gap-2" aria-hidden="true">
        <Icon icon={ICONS[reason]} size={16} tone="muted" />
        <Text as="span" variant="body" weight="medium" tone="secondary">
          {cancelledLabel(reason, movedTo)}
        </Text>
      </div>
      {untracked ? (
        <Text variant="body" tone="secondary">
          {elsewhere
            ? `It stays in ${expertName}'s chat, and nothing shows on Home.`
            : `${expertName} will answer here in the chat and nothing shows on Home.`}
        </Text>
      ) : null}
      {moved ? (
        <Text variant="body" tone="secondary">
          It runs in {moved.name}&apos;s chat now.
        </Text>
      ) : null}
      {untracked && onTrack ? (
        <div className="pt-1.5">
          <Button
            variant="secondary"
            size="small"
            loading={isTracking}
            onClick={onTrack}
          >
            {elsewhere ? "Track it" : "Track this chat"}
          </Button>
        </div>
      ) : null}
      {moved ? (
        <div className="pt-1.5">
          {/* The chat lands on the card itself, so Next does not scroll first. */}
          <Button
            as="NextLink"
            href={moved.chatHref}
            scroll={false}
            variant="secondary"
            size="small"
          >
            Open {moved.name}&apos;s chat
          </Button>
        </div>
      ) : null}
    </div>
  );
}
