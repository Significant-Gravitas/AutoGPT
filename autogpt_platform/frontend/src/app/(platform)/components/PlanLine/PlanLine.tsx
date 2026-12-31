import { InformationCircleIcon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import {
  planLineSentence,
  dependsOnConnection,
  type PlanLinePlace,
} from "./plan-line-words";
import { PlanLink } from "./PlanLink";
import { useChatWork } from "./useChatWork";

interface Props {
  // The active organization unless given, such as the one a workflow is in.
  organizationID?: string | null;
  place?: PlanLinePlace;
  // The top of a box that is off, in place of a line under a control.
  isJoined?: boolean;
  // Joined to a box that draws its own top strip.
  isFrameless?: boolean;
  // Layout alone.
  className?: string;
}

// Why work is off in an organization whose plan has stopped, and the one thing
// this person can do. Nothing while work can start.
export function PlanLine({
  organizationID,
  place = "page",
  isJoined = false,
  isFrameless = false,
  className,
}: Props) {
  const { stoppedPlan: plan, orgName } = useOrgWork(organizationID);
  const chats = useChatWork(organizationID, {
    enabled: dependsOnConnection(place),
  });
  // Without a plan, the sentence depends on what the person's chats run on.
  if (!plan || chats.isLoading) return null;

  const sentence = planLineSentence({
    plan,
    orgName,
    place,
    areChatsOff: chats.offReason !== null,
  });
  const link = (
    <PlanLink plan={plan} organizationID={organizationID} isQuiet={isJoined} />
  );
  const icon = (
    <Icon
      icon={InformationCircleIcon}
      size={16}
      tone="muted"
      className="mt-0.5 shrink-0"
    />
  );

  if (isJoined)
    return (
      <div
        role="status"
        className={
          isFrameless
            ? "flex items-start gap-2"
            : "flex items-start gap-2 border-b border-separator bg-surface-muted px-4 py-3"
        }
      >
        {icon}
        {/* The link goes below where the box, not the window, is narrow. */}
        <div className="flex min-w-0 flex-1 flex-wrap items-start justify-between gap-x-6 gap-y-1">
          <Text
            variant="small"
            tone="body"
            className="min-w-0 grow basis-60 break-words"
          >
            {sentence}
          </Text>
          {link}
        </div>
      </div>
    );

  return (
    <div role="status" className={cn("flex items-start gap-2", className)}>
      {icon}
      <Text variant="small" tone="secondary" className="min-w-0 break-words">
        {sentence} {link}
      </Text>
    </div>
  );
}
