"use client";

import {
  PlusSignIcon,
  SquareLock01Icon,
  UserMultipleIcon,
  WorkflowIcon,
} from "@hugeicons/core-free-icons";
import { useRouter } from "next/navigation";
import { useId } from "react";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { getTeamBoxTone } from "@/components/atoms/TeamTile/helpers";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { FaceRow } from "../../../../../components/FaceRow/FaceRow";
import { teamInSentence } from "../../../../../helpers";
import { type TeamTab, countMembers } from "../../../../helpers";
import { newWorkflowInTeam } from "../../../../startInTeam";
import { RowsSkeleton } from "../../../TeamPlaceSkeleton";
import { formatRunTime } from "../../helpers";
import { BoxHeading } from "../BoxHeading";
import { LoadFailed, ROW_CLASS, RowArrow, RowList } from "../RowList";
import { useTeamBox } from "./useTeamBox";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  onOpenTab: (tab: TeamTab) => void;
  onAddPeople: () => void;
}

/** What everyone in the team shares, in the team's colour. */
export function TeamBox({
  orgID,
  orgName,
  team,
  onOpenTab,
  onAddPeople,
}: Props) {
  const router = useRouter();
  const aboutID = useId();
  const { offReason } = useOrgWork(orgID);
  // Under the faces when they are off, which come first on the page.
  const chats = useChatWork(orgID);
  const isLineElsewhere = chats.offReason !== null || chats.isLoading;
  const {
    now,
    mayChange,
    sharing,
    workflows,
    workflowCount,
    isWorkflowsLoading,
    isWorkflowsError,
    refetchWorkflows,
    members,
    aboutMembers,
    isMembersLoading,
    isMembersError,
    refetchMembers,
  } = useTeamBox({ orgID, orgName, team });
  const title = `Everyone in ${teamInSentence(team.name)}`;

  return (
    <section
      aria-label={title}
      className={cn(
        "flex min-w-0 flex-col gap-3 rounded-2xl border p-4",
        getTeamBoxTone(team.id, team.is_default),
      )}
    >
      <BoxHeading
        icon={UserMultipleIcon}
        title={title}
        detail={sharing}
        onTint
      />
      {team.join_policy === "OPEN" ? null : (
        <div className="flex items-center gap-2 px-1 text-foreground-secondary">
          <Icon icon={SquareLock01Icon} size={14} className="shrink-0" />
          <Text variant="small" tone="secondary">
            Private
          </Text>
        </div>
      )}
      {isWorkflowsError ? (
        <LoadFailed
          message={`We couldn't load ${team.name}'s workflows.`}
          onRetry={() => void refetchWorkflows()}
        />
      ) : isWorkflowsLoading ? (
        <RowsSkeleton />
      ) : workflows.length ? (
        <RowList>
          {workflows.map((workflow) => (
            <WorkflowRow
              key={workflow.id}
              workflow={workflow}
              now={now}
              onOpen={() => onOpenTab("workflows")}
            />
          ))}
          <li>
            <button
              type="button"
              className={ROW_CLASS}
              onClick={() => onOpenTab("workflows")}
            >
              <Text
                as="span"
                variant="body"
                weight="medium"
                tone="secondary"
                className="min-w-0 flex-1"
              >
                {workflowCount === 1
                  ? "1 workflow"
                  : `All ${workflowCount} workflows`}
              </Text>
              <RowArrow />
            </button>
          </li>
        </RowList>
      ) : (
        <>
          <div className="flex items-center justify-between gap-3 rounded-lg border border-separator bg-surface px-4 py-3">
            <Text variant="body" tone="secondary">
              No workflows yet
            </Text>
            <ReadOnlyReasonTooltip reason={offReason}>
              <Button
                variant="secondary"
                size="row"
                leadingIcon={PlusSignIcon}
                disabled={offReason !== null}
                onClick={() => router.push(newWorkflowInTeam(orgID, team.id))}
              >
                New workflow
              </Button>
            </ReadOnlyReasonTooltip>
          </div>
          {isLineElsewhere ? null : <PlanLine organizationID={orgID} />}
        </>
      )}
      {isMembersError ? (
        <LoadFailed
          message={`We couldn't load ${team.name}'s members.`}
          onRetry={() => void refetchMembers()}
        />
      ) : isMembersLoading ? (
        <RowsSkeleton />
      ) : (
        <RowList>
          <li className="relative flex items-center gap-3 px-4 py-3 transition-colors duration-fast has-[[data-row]:hover]:bg-surface-hover">
            <div className="flex min-w-0 flex-1 flex-col gap-1.5">
              <div className="flex items-center gap-2">
                <FaceRow people={members} />
                {mayChange && !team.is_default ? (
                  <button
                    type="button"
                    aria-label="Add people"
                    onClick={onAddPeople}
                    className="relative z-raised inline-flex size-6 items-center justify-center rounded-full border border-dashed border-border-strong text-foreground-secondary hover:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none"
                  >
                    <Icon icon={PlusSignIcon} size={12} />
                  </button>
                ) : null}
              </div>
              <div className="flex min-w-0 flex-wrap items-baseline gap-x-2">
                {/* The whole row opens Members, but for the button in it. */}
                <button
                  type="button"
                  data-row
                  aria-describedby={aboutID}
                  onClick={() => onOpenTab("members")}
                  className="shrink-0 rounded-sm after:absolute after:inset-0 focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none"
                >
                  <Text as="span" variant="body" weight="medium">
                    {countMembers(team.member_count)}
                  </Text>
                </button>
                <Text variant="small" tone="muted" id={aboutID}>
                  {aboutMembers}
                </Text>
              </div>
            </div>
            <RowArrow />
          </li>
        </RowList>
      )}
    </section>
  );
}

interface WorkflowRowProps {
  workflow: LibraryAgent;
  now: number;
  onOpen: () => void;
}

function WorkflowRow({ workflow, now, onOpen }: WorkflowRowProps) {
  const details = [
    // The server's word for someone without a public profile.
    workflow.creator_name === "Unknown" ? null : workflow.creator_name,
    workflow.last_run_at
      ? `ran ${formatRunTime(workflow.last_run_at, now)}`
      : null,
  ].filter(Boolean);

  return (
    <li>
      <button type="button" className={ROW_CLASS} onClick={onOpen}>
        <span className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-separator bg-surface-muted text-foreground-secondary">
          <Icon icon={WorkflowIcon} size={16} />
        </span>
        <span className="flex min-w-0 flex-1 flex-col">
          <Text as="span" variant="body" weight="medium" className="truncate">
            {workflow.name}
          </Text>
          {details.length ? (
            <Text as="span" variant="small" tone="muted" className="truncate">
              {details.join(" · ")}
            </Text>
          ) : null}
        </span>
        <RowArrow />
      </button>
    </li>
  );
}
