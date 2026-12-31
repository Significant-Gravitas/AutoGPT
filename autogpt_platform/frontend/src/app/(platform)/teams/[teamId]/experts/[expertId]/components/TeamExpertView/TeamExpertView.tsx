"use client";

import {
  CoinsDollarIcon,
  DashboardSquare01Icon,
  WorkflowSquare01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { notFound } from "next/navigation";

import {
  PROFILE_TABS_INDICATOR_CLASS,
  PROFILE_TABS_LIST_CLASS,
  PROFILE_TABS_TRIGGER_CLASS,
} from "@/app/(platform)/experts/helpers";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import {
  TEAM_EXPERT_TABS,
  type TeamExpertTab,
  useTeamExpertTab,
} from "../../useTeamExpertTab";
import { BackLink } from "../BackLink";
import { LimitsTab } from "../LimitsTab";
import { OverviewTab } from "../OverviewTab/OverviewTab";
import { TeamExpertHeader } from "../TeamExpertHeader";
import { WorkflowsTab } from "../WorkflowsTab";
import { useTeamExpertView } from "./useTeamExpertView";

const MAIN_CLASS =
  "container min-h-screen max-w-[1180px] space-y-5 px-4 pb-16 pt-6 sm:px-8 md:px-12";

const TABS: Record<TeamExpertTab, { label: string; icon: IconSvgElement }> = {
  basics: { label: "Overview", icon: DashboardSquare01Icon },
  workflows: { label: "Workflows", icon: WorkflowSquare01Icon },
  limits: { label: "Limits", icon: CoinsDollarIcon },
};

interface Props {
  orgID: string;
  teamID: string;
  expertID: string;
}

/** A team's expert: what stands on every tab, and the open tab. */
export function TeamExpertView({ orgID, teamID, expertID }: Props) {
  const { expert, permissions, team, isHidden, isError, refetch } =
    useTeamExpertView({ orgID, teamID, expertID });
  const { tab, openTab } = useTeamExpertTab();

  if (isHidden) notFound();
  if (expert && permissions && team) {
    const isInTeam = permissions.access !== "view";
    return (
      <main className={MAIN_CLASS}>
        <BackLink team={team} isInTeam={isInTeam} />
        <TeamExpertHeader
          expert={expert}
          team={team}
          permissions={permissions}
        />
        {isInTeam ? (
          <TabsLine variant="compact" value={tab} onValueChange={openTab}>
            <TabsLineList
              flush={false}
              // oxlint-disable-next-line design-system/require-static-classes -- the pill tabs share their classes with a person's own expert; TabsLine has no pill variant
              className={PROFILE_TABS_LIST_CLASS}
              // oxlint-disable-next-line design-system/require-static-classes -- the pill tabs share their classes with a person's own expert; TabsLine has no pill variant
              indicatorClassName={PROFILE_TABS_INDICATOR_CLASS}
            >
              {TEAM_EXPERT_TABS.map((value) => (
                <TabsLineTrigger
                  // oxlint-disable-next-line design-system/require-static-classes -- the pill tabs share their classes with a person's own expert; TabsLine has no pill variant
                  className={PROFILE_TABS_TRIGGER_CLASS}
                  key={value}
                  value={value}
                  icon={TABS[value].icon}
                >
                  <span className="max-sm:sr-only">{TABS[value].label}</span>
                </TabsLineTrigger>
              ))}
            </TabsLineList>
            <TabsLineContent value="basics">
              <OverviewTab
                expert={expert}
                team={team}
                canManage={permissions.can_manage}
              />
            </TabsLineContent>
            <TabsLineContent value="workflows">
              <WorkflowsTab expert={expert} />
            </TabsLineContent>
            <TabsLineContent value="limits">
              <LimitsTab expert={expert} team={team} />
            </TabsLineContent>
          </TabsLine>
        ) : (
          <OverviewTab expert={expert} team={team} canManage={false} />
        )}
      </main>
    );
  }
  if (isError) {
    return (
      <main className={MAIN_CLASS}>
        <BackLink team={team} isInTeam />
        <ErrorCard
          context="this expert"
          hint="We could not load this expert."
          onRetry={refetch}
        />
      </main>
    );
  }
  return <TeamExpertSkeleton />;
}

export function TeamExpertSkeleton() {
  return (
    <main className={MAIN_CLASS}>
      <Skeleton className="h-20 w-full rounded-xl" />
      <Skeleton className="h-10 w-full rounded-xl" />
      <Skeleton className="h-48 w-full rounded-xl" />
    </main>
  );
}
