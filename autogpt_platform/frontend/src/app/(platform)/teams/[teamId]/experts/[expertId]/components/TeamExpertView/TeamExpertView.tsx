"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import {
  CoinsDollarIcon,
  DashboardSquare01Icon,
  PlayIcon,
  PlugSocketIcon,
  RepeatIcon,
  WorkflowSquare01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { notFound, usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { TeamSoulDrawer } from "@/app/(platform)/experts/components/SoulDrawer/TeamSoulDrawer";
import { useKeptSoul } from "@/app/(platform)/experts/components/SoulDrawer/useKeptSoul";
import { TeamBudgetDialog } from "@/app/(platform)/experts/components/TeamSection/TeamBudgetDialog";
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
import { cn } from "@/lib/utils";
import { useTeamExpertActions } from "@/services/experts/useTeamExpertActions";

import { TeamElsewhere } from "../../../../components/TeamElsewhere/TeamElsewhere";
import { getWayBack } from "../../helpers";
import {
  TEAM_EXPERT_TABS,
  type TeamExpertTab,
  useTeamExpertTab,
} from "../../useTeamExpertTab";
import { BackLink } from "../BackLink";
import { ConnectionsTab } from "../ConnectionsTab";
import { LimitsTab } from "../LimitsTab";
import { NeedsYou } from "../NeedsYou";
import { NotInTeamBox } from "../NotInTeamBox";
import { OverviewTab } from "../OverviewTab/OverviewTab";
import { NewNoticeDialog } from "../RoutinesTab/components/NewNoticeDialog";
import { RoutinesTab } from "../RoutinesTab/RoutinesTab";
import { useRoutineManaging } from "../RoutinesTab/useRoutineManaging";
import { RunsTab } from "../RunsTab/RunsTab";
import { TeamExpertHeader } from "../TeamExpertHeader";
import { WorkflowsTab } from "../WorkflowsTab/WorkflowsTab";
import { useTeamExpertView } from "./useTeamExpertView";

const PAGE_CLASS =
  "container min-h-screen max-w-[1180px] space-y-5 px-4 pb-16 pt-6 sm:px-8 md:px-12";

const TABS: Record<TeamExpertTab, { label: string; icon: IconSvgElement }> = {
  basics: { label: "Overview", icon: DashboardSquare01Icon },
  routines: { label: "Routines", icon: RepeatIcon },
  runs: { label: "Runs", icon: PlayIcon },
  workflows: { label: "Workflows", icon: WorkflowSquare01Icon },
  connections: { label: "Connections", icon: PlugSocketIcon },
  limits: { label: "Limits", icon: CoinsDollarIcon },
};

interface Props {
  orgID: string;
  orgName: string;
  teamID: string;
  expertID: string;
  /** Its own address, after its team's. */
  within: string;
}

/** A team's expert: what stands on every tab, and the open tab. */
export function TeamExpertView({
  orgID,
  orgName,
  teamID,
  expertID,
  within,
}: Props) {
  const {
    expert,
    permissions,
    limitsUsed,
    waitsForApproval,
    askedAt,
    team,
    isTeamHidden,
    isHidden,
    isError,
    refetch,
  } = useTeamExpertView({ orgID, teamID, expertID });
  // The team may be in another organization of the person's.
  if (isTeamHidden) {
    return (
      <TeamElsewhere
        teamID={teamID}
        within={within}
        otherwise={<ExpertNotFound />}
      />
    );
  }
  if (isHidden) notFound();
  if (expert && permissions && team) {
    return (
      <Shown
        orgName={orgName}
        expert={expert}
        permissions={permissions}
        limitsUsed={limitsUsed}
        waitsForApproval={waitsForApproval}
        askedAt={askedAt}
        team={team}
      />
    );
  }
  if (isError) {
    return (
      <div className={PAGE_CLASS}>
        <BackLink team={team} isInTeam />
        <ErrorCard
          context="this expert"
          hint="We could not load this expert."
          onRetry={refetch}
        />
      </div>
    );
  }
  return <TeamExpertSkeleton />;
}

function ExpertNotFound(): never {
  notFound();
}

export function TeamExpertSkeleton() {
  return (
    <div className={PAGE_CLASS}>
      <Skeleton className="h-20 w-full rounded-xl" />
      <Skeleton className="h-10 w-full rounded-xl" />
      <Skeleton className="h-48 w-full rounded-xl" />
    </div>
  );
}

interface ShownProps {
  orgName: string;
  expert: TeamExpert;
  permissions: TeamExpertPermissions;
  limitsUsed: TeamExpertLimitsUsed | null;
  waitsForApproval: boolean;
  askedAt: number;
  team: TeamResponse;
}

function Shown({
  orgName,
  expert,
  permissions,
  limitsUsed,
  waitsForApproval,
  askedAt,
  team,
}: ShownProps) {
  const router = useRouter();
  const pathname = usePathname();
  const { tab, openTab } = useTeamExpertTab();
  const managing = useRoutineManaging({
    expert,
    isTabOpen: tab === "routines",
    openRoutine: (routine) => openTab("routines", { routine }),
  });
  const [isTabOpenedHere, setIsTabOpenedHere] = useState(false);
  // Not for a later way back to Runs, or a link to it.
  useEffect(() => {
    if (tab !== "runs") setIsTabOpenedHere(false);
  }, [tab]);
  const isInTeam = permissions.access !== "view";
  const back = getWayBack(team, isInTeam);
  const [isSoulOpen, setIsSoulOpen] = useState(false);
  const [soulKey, setSoulKey] = useState(0);
  const keptSoul = useKeptSoul();

  // Whoever has gone elsewhere meanwhile stays there.
  function leave() {
    if (window.location.pathname === pathname) router.push(back.href);
  }

  const actions = useTeamExpertActions(expert, { onFired: leave });

  // Each opening is a panel of its own, also while the last one slides away.
  function openSoul() {
    if (isSoulOpen) return;
    setSoulKey((key) => key + 1);
    setIsSoulOpen(true);
  }

  const overview = (
    <OverviewTab
      expert={expert}
      team={team}
      orgName={orgName}
      canManage={permissions.can_manage}
      limitsUsed={limitsUsed}
      onReadSoul={openSoul}
      onOpenTab={
        isInTeam
          ? (...to) => {
              setIsTabOpenedHere(true);
              openTab(...to);
            }
          : undefined
      }
    />
  );

  return (
    <div className="flex w-full">
      <div className={cn(PAGE_CLASS, "min-w-0 flex-1")}>
        <BackLink team={team} isInTeam={isInTeam} />
        <TeamExpertHeader
          expert={expert}
          team={team}
          permissions={permissions}
          limitsUsed={limitsUsed}
          isSoulWaiting={keptSoul.kept !== null && !isSoulOpen}
          onEditSoul={openSoul}
          actions={actions}
        />
        {/* Not for somebody who has nothing here that could be off. */}
        {permissions.can_manage ? (
          <PlanLine organizationID={expert.organization_id} />
        ) : null}
        {isInTeam ? (
          <NeedsYou
            expert={expert}
            team={team}
            canManage={permissions.can_manage}
            limitsUsed={limitsUsed}
            waitsForApproval={waitsForApproval}
            isFiring={actions.isFiring}
          />
        ) : null}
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
            <TabsLineContent value="basics">{overview}</TabsLineContent>
            <TabsLineContent value="routines">
              <RoutinesTab
                managing={managing}
                expert={expert}
                team={team}
                orgName={orgName}
                canManage={permissions.can_manage}
              />
            </TabsLineContent>
            <TabsLineContent value="runs">
              <RunsTab
                expert={expert}
                team={team}
                isOpenedHere={isTabOpenedHere}
              />
            </TabsLineContent>
            <TabsLineContent value="workflows">
              <WorkflowsTab
                expert={expert}
                teamName={team.name}
                canManage={permissions.can_manage}
              />
            </TabsLineContent>
            <TabsLineContent value="connections">
              <ConnectionsTab
                expert={expert}
                team={team}
                orgName={orgName}
                canManage={permissions.can_manage}
              />
            </TabsLineContent>
            <TabsLineContent value="limits">
              <LimitsTab
                expert={expert}
                team={team}
                used={limitsUsed}
                askedAt={askedAt}
                canManage={permissions.can_manage}
                onChange={actions.openBudget}
              />
            </TabsLineContent>
          </TabsLine>
        ) : (
          <>
            {overview}
            <NotInTeamBox
              expert={expert}
              team={team}
              canStop={permissions.can_stop}
            />
          </>
        )}
      </div>
      {permissions.can_manage ? (
        <TeamBudgetDialog
          expert={expert}
          team={{ name: team.name, memberCount: team.member_count }}
          isOpen={actions.isBudgetOpen}
          onClose={actions.closeBudget}
        />
      ) : null}
      {managing.dialog?.kind === "new-notice" ? (
        <NewNoticeDialog
          shown={managing.dialog}
          requests={managing.requests}
          onClose={managing.closeDialog}
        />
      ) : null}
      <TeamSoulDrawer
        key={soulKey}
        expert={isSoulOpen ? expert : null}
        canEdit={permissions.can_manage}
        keptSoul={keptSoul}
        onClose={() => setIsSoulOpen(false)}
      />
    </div>
  );
}
