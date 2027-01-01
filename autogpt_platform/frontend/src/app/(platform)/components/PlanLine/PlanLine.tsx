import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { useContext, useEffect } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { StoppedPlan } from "@/services/org-team/plan-status";
import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import {
  dependsOnConnection,
  planLineSentence,
  speaksForThePage,
  type PlanLinePlace,
} from "./plan-line-words";
import { PlanLineShownContext } from "./PlanLineShownContext";
import { PlanLink } from "./PlanLink";
import { useChatWork } from "./useChatWork";

interface Props {
  // The active organization unless given, such as the one a workflow is in.
  organizationID?: string | null;
  place?: PlanLinePlace;
  // Chats here start on the person's saved connection (`useChatWork`).
  startsOnSaved?: boolean;
  // The top of a box that is off, in place of a line under a control.
  isJoined?: boolean;
  // Joined to a box that draws its own top strip.
  isFrameless?: boolean;
  // Layout alone.
  className?: string;
  /** Told whether the line is on the page, which can be later than the plan. */
  onShownChange?: (isShown: boolean) => void;
}

// Why work is off in an organization whose plan has stopped, and the one thing
// this person can do. Nothing while work can start.
export function PlanLine(props: Props) {
  const { stoppedPlan, orgName } = useOrgWork(props.organizationID);
  if (!stoppedPlan) return null;
  return <StoppedLine {...props} plan={stoppedPlan} orgName={orgName} />;
}

interface StoppedLineProps extends Props {
  plan: StoppedPlan;
  orgName: string;
}

function StoppedLine({
  plan,
  orgName,
  organizationID,
  place = "page",
  startsOnSaved = false,
  isJoined = false,
  isFrameless = false,
  className,
  onShownChange,
}: StoppedLineProps) {
  const chats = useChatWork(organizationID, {
    enabled: dependsOnConnection(place),
    startsOnSaved,
  });
  // The link to the owner waits for the members, and the sentence with it, but
  // not through one failed try after another.
  const people = useOrgPeople(organizationID);
  const isLinkComing = !plan.can_renew && !people.isAnswered;
  // Without a plan, the sentence depends on what the person's chats run on.
  const isShown = !chats.isLoading && !isLinkComing;
  const tellPage = useContext(PlanLineShownContext);
  useEffect(() => {
    if (!isShown) return;
    onShownChange?.(true);
    tellPage?.(true);
    return () => {
      onShownChange?.(false);
      tellPage?.(false);
    };
  }, [isShown, onShownChange, tellPage]);
  if (!isShown) return null;

  const sentence = planLineSentence({
    plan,
    orgName,
    place,
    areChatsOff: chats.offReason !== null,
  });
  const link = (
    <PlanLink
      plan={plan}
      organizationID={organizationID}
      look={isJoined ? "quiet-link" : "link"}
    />
  );
  // Read aloud where it speaks for the whole page. Under one of several controls
  // it would be read once for each; there the control carries the reason.
  const role = speaksForThePage(place) ? "status" : undefined;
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
        role={role}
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
    <div role={role} className={cn("flex items-start gap-2", className)}>
      {icon}
      <Text variant="small" tone="secondary" className="min-w-0 break-words">
        {sentence} {link}
      </Text>
    </div>
  );
}
