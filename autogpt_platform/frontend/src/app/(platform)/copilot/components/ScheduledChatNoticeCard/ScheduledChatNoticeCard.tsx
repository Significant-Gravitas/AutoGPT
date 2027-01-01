"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { PlanLink } from "@/app/(platform)/components/PlanLine/PlanLink";
import { PlanNote } from "@/app/(platform)/components/PlanLine/PlanNote";
import { waitsUntil } from "@/services/org-team/plan-status";
import { useBillingOrg } from "@/services/usageExperience/useBillingOrg";
import { useChatUsageOrganization } from "../../ChatUsageOrganizationContext";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { AttentionCard } from "@/components/organisms/AttentionCard/AttentionCard";
import { ConnectServiceDialog } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/ConnectServiceDialog";
import {
  Alert01Icon,
  CheckmarkCircle02Icon,
  Clock01Icon,
  CreditCardIcon,
  PauseIcon,
  PlugSocketIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { RunLessOftenDialog } from "./components/RunLessOftenDialog/RunLessOftenDialog";
import type { NoticeAction, ScheduledChatNotice } from "./helpers";
import { useScheduledChatNoticeCard } from "./useScheduledChatNoticeCard";

interface Props {
  notice: ScheduledChatNotice;
  sessionID?: string | null;
}

// What the server refuses once the plan has stopped.
const WORK_ACTIONS: NoticeAction["kind"][] = [
  "resume",
  "run_less_often",
  "reconnect",
];

const REASON_ICONS: Record<string, IconSvgElement> = {
  usage: Clock01Icon,
  no_plan: CreditCardIcon,
  codex_access: PlugSocketIcon,
  connection: PlugSocketIcon,
  chat_link: PlugSocketIcon,
  budget: PauseIcon,
  error: Alert01Icon,
  resumed: CheckmarkCircle02Icon,
};

export function ScheduledChatNoticeCard({ notice, sessionID = null }: Props) {
  const card = useScheduledChatNoticeCard({
    scheduleKey: notice.scheduleKey,
    sessionID,
  });
  const icon = REASON_ICONS[notice.reason] ?? Clock01Icon;
  const showActions = notice.actions.length > 0;
  const organizationID = useChatUsageOrganization();
  const { stoppedPlan, orgName, offReason } = useOrgWork(organizationID);
  const { offReason: chatOffReason } = useChatWork(organizationID);
  const { isTeamOrg } = useBillingOrg(organizationID);
  const isWaiting =
    stoppedPlan !== null &&
    notice.actions.some(({ kind }) => WORK_ACTIONS.includes(kind));

  function renderAction(action: NoticeAction) {
    // Nobody chooses a company's plan here: its owner writes to AutoGPT, and a
    // member to the owner. Once it runs again there is nothing to ask for.
    if (action.kind === "link" && notice.reason === "no_plan" && isTeamOrg) {
      return stoppedPlan ? (
        <PlanLink
          key="plan"
          plan={stoppedPlan}
          organizationID={organizationID}
          look="button"
        />
      ) : null;
    }
    if (action.kind === "link") {
      return (
        <Button
          key={`link-${action.href}`}
          as="NextLink"
          href={action.href}
          variant="secondary"
          size="small"
        >
          {action.label}
        </Button>
      );
    }
    if (action.kind === "run_less_often") {
      return (
        <WorkButton
          offReason={offReason}
          key="run-less-often"
          variant="secondary"
          size="small"
          onClick={() => card.setLessOftenOpen(true)}
        >
          {action.label}
        </WorkButton>
      );
    }
    if (action.kind === "reconnect") {
      return (
        <WorkButton
          offReason={offReason}
          key={`reconnect-${action.provider}`}
          variant="secondary"
          size="small"
          onClick={() => card.openConnect(action.provider)}
        >
          {action.label}
        </WorkButton>
      );
    }
    return (
      <WorkButton
        offReason={offReason}
        key="resume"
        variant="secondary"
        size="small"
        loading={card.isResuming}
        disabled={card.resumed}
        onClick={card.resume}
      >
        {card.resumed ? "Resumed" : action.label}
      </WorkButton>
    );
  }

  return (
    <AttentionCard.Root
      variant="outline"
      density="comfortable"
      className="max-w-md"
      data-testid="scheduled-chat-notice"
    >
      <AttentionCard.Row align="start">
        <AttentionCard.Icon nudge>
          <Icon icon={icon} size={18} />
        </AttentionCard.Icon>
        <AttentionCard.Content>
          <Text variant="body" weight="medium" leading="5" tone="primary">
            {notice.headline}
          </Text>
          <Text variant="body" leading="5" tone="muted" className="mt-1">
            {notice.body}
          </Text>
          {showActions ? (
            <AttentionCard.Actions placement="below">
              {notice.actions.map(renderAction)}
            </AttentionCard.Actions>
          ) : null}
          {/* In a chat that takes nothing new, its box says so. */}
          {isWaiting && !chatOffReason ? (
            <PlanNote className="mt-3">
              {waitsUntil(stoppedPlan, orgName)}
            </PlanNote>
          ) : null}
        </AttentionCard.Content>
      </AttentionCard.Row>
      {notice.scheduleKey && card.lessOftenOpen ? (
        <RunLessOftenDialog
          scheduleKey={notice.scheduleKey}
          isOpen
          setIsOpen={card.setLessOftenOpen}
        />
      ) : null}
      {card.connectProvider ? (
        <ConnectServiceDialog
          open
          onOpenChange={(open) => {
            if (!open) card.closeConnect();
          }}
          initialProviderId={card.connectProvider}
          onConnected={card.handleConnected}
        />
      ) : null}
    </AttentionCard.Root>
  );
}
