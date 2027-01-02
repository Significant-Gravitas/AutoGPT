import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { Expert } from "@/app/api/__generated__/models/expert";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  BubbleChatIcon,
  Calendar03Icon,
  FlashIcon,
  PlusSignIcon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import Link from "next/link";
import { MouseEvent } from "react";

import { ExpertCardBody } from "./components/ExpertCardBody";
import { IntegrationIcons } from "./components/IntegrationIcons";

import { SpendMeter } from "./components/SpendMeter";
import {
  getExpertRosterStatus,
  getWeeklySpend,
  getThisWeekSpendLabel,
  getWeeklySpendLabel,
} from "../../helpers";
import { CardStat } from "../CardStats";
import { EditBudgetDialog } from "../../[expertId]/components/EditBudgetDialog/EditBudgetDialog";
import { ExpertNotices } from "../ExpertNotices";
import { FireExpertDialog } from "../FireExpertDialog/FireExpertDialog";
import { FireExpertMenu } from "../FireExpertMenu/FireExpertMenu";
import { EditSoulButton } from "../SoulDrawer/EditSoulButton";
import { useIsSoulWaiting } from "../SoulDrawer/useKeptSoul";
import { useExpertTeamCard } from "./useExpertTeamCard";

interface Props {
  expert: Expert;
  schedules: GraphExecutionJobInfo[];
  isInCompany: boolean;
  /** Why nothing new can be started, and why no chat can. */
  offReason: string | null;
  chatOffReason: string | null;
  onInstallWorkflow: (expertId: string) => void;
  isSoulOpen: boolean;
  onEditSoul: (expertId: string) => void;
  onChat: (expertId: string) => void;
}

export function ExpertTeamCard({
  expert,
  schedules,
  isInCompany,
  offReason,
  chatOffReason,
  onInstallWorkflow,
  isSoulOpen,
  onEditSoul,
  onChat,
}: Props) {
  const isSoulWaiting = useIsSoulWaiting(expert.id);
  const weeklySpend = getWeeklySpend(expert);
  const {
    handleResume,
    isResuming,
    retrySetup,
    isRetryingSetup,
    isFireOpen,
    openFire,
    closeFire,
    isBudgetOpen,
    openBudget,
    closeBudget,
  } = useExpertTeamCard(expert);
  const isAutoModeEnabled = useGetFlag(Flag.COPILOT_AUTO_MODE);

  function handleInstallClick() {
    onInstallWorkflow(expert.id);
  }

  function handleEditSoulClick(event: MouseEvent) {
    event.stopPropagation();
    onEditSoul(expert.id);
  }

  return (
    <div className="relative flex flex-col overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm">
      {/* Floated over the cover so the whole body stays one link target. */}
      <div className="absolute top-4 right-4 z-raised flex items-center gap-1.5">
        <EditSoulButton
          isOnCard
          isWaiting={isSoulWaiting && !isSoulOpen}
          onClick={handleEditSoulClick}
        />
        <FireExpertMenu
          expertName={expert.name}
          onFire={openFire}
          onEditBudget={openBudget}
          connectionsHref={
            isInCompany ? `/experts/${expert.id}?tab=integrations` : undefined
          }
          testId="expert-card-actions"
        />
      </div>

      <Link
        href={`/experts/${expert.id}`}
        aria-label={`View ${expert.name}`}
        className="flex flex-1 flex-col items-center p-2 pb-4"
      >
        <ExpertCardBody
          expert={expert}
          status={getExpertRosterStatus(expert)}
          meter={
            <div className="mt-2 flex min-w-0 flex-1 flex-col gap-1">
              <div className="flex items-baseline justify-between gap-2 tabular-nums">
                <Text variant="small" weight="medium" tone="secondary">
                  Budget
                </Text>
                <Text variant="small" weight="medium" tone="secondary">
                  {getWeeklySpendLabel(expert)}
                </Text>
              </div>
              <SpendMeter
                spent={weeklySpend?.spent ?? 0}
                budget={weeklySpend?.budget ?? 1}
                muted={!weeklySpend}
              />
            </div>
          }
          badges={
            <>
              {isAutoModeEnabled && expert.autopilot_mode === "unsupervised" ? (
                <Badge variant="warning" size="small">
                  Unsupervised
                </Badge>
              ) : null}
              <IntegrationIcons
                expertName={expert.name}
                providers={expert.credential_providers ?? []}
              />
            </>
          }
          stats={
            <>
              <CardStat
                icon={Calendar03Icon}
                label="Schedules"
                singular="schedule"
                count={schedules.length}
              />
              <CardStat
                icon={SparklesIcon}
                label="Skills"
                singular="skill"
                count={expert.skills.length}
              />
              <CardStat
                icon={FlashIcon}
                label="Workflows"
                singular="workflow"
                count={expert.workflows.length}
              />
            </>
          }
        />
      </Link>

      <ExpertNotices
        expert={expert}
        isRetryingSetup={isRetryingSetup}
        onRetrySetup={retrySetup}
        isResuming={isResuming}
        offReason={offReason}
        onResume={handleResume}
      />

      <div className="flex items-center gap-2 px-4 pb-4">
        <ReadOnlyReasonTooltip reason={chatOffReason} className="flex-1">
          <Button
            variant="secondary"
            size="small"
            className="flex-1"
            leadingIcon={BubbleChatIcon}
            disabled={chatOffReason !== null}
            onClick={() => onChat(expert.id)}
          >
            Chat
          </Button>
        </ReadOnlyReasonTooltip>
        <ReadOnlyReasonTooltip reason={offReason} className="flex-1">
          <Button
            variant="secondary"
            size="small"
            className="flex-1"
            leadingIcon={PlusSignIcon}
            disabled={offReason !== null}
            onClick={handleInstallClick}
          >
            Install workflow
          </Button>
        </ReadOnlyReasonTooltip>
      </div>

      <EditBudgetDialog
        expert={expert}
        note={`This week: ${getThisWeekSpendLabel(expert)}`}
        open={isBudgetOpen}
        onClose={closeBudget}
      />

      <FireExpertDialog
        expertId={expert.id}
        expertName={expert.name}
        open={isFireOpen}
        onClose={closeFire}
      />
    </div>
  );
}
