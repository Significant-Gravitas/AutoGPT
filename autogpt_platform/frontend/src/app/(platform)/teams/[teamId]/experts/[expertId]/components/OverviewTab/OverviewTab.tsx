import {
  AiBrain01Icon,
  CoinsDollarIcon,
  RepeatIcon,
} from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { StatTile } from "@/app/(platform)/experts/[expertId]/components/ExpertOverview/components/StatTile";
import { getBioLead } from "@/app/(platform)/experts/[expertId]/components/ExpertOverview/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { describeSpentTile } from "../../helpers";
import { useTeamRoutines } from "../../useTeamRoutines";
import type { useTeamExpertTab } from "../../useTeamExpertTab";
import { describeRoutineTile, sayNothingRuns } from "../RoutinesTab/helpers";
import { LatestRuns, RunsTile } from "./RunsOverview";
import { useOverviewLine } from "./useOverviewLine";
import { WorksWith } from "./WorksWith";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  orgName: string;
  canManage: boolean;
  /** Null when it isn't known. */
  limitsUsed: TeamExpertLimitsUsed | null;
  onReadSoul: () => void;
  /** Left out for somebody outside the team, who has no tabs. */
  onOpenTab?: ReturnType<typeof useTeamExpertTab>["openTab"];
}

/** What the expert says of itself, and who brought it or who to ask. */
export function OverviewTab({
  expert,
  team,
  orgName,
  canManage,
  limitsUsed,
  onReadSoul,
  onOpenTab,
}: Props) {
  const { line, hasFailed, retry } = useOverviewLine({
    expert,
    team,
    canManage,
  });

  return (
    <div className="flex flex-col gap-5">
      <div className="flex max-w-4xl flex-col gap-2">
        {expert.bio ? <OwnWords text={getBioLead(expert.bio)} /> : null}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          {line ? (
            <Text variant="small" tone="muted">
              {line}
            </Text>
          ) : null}
          {/* Who manages the expert has "Edit Soul" over the tabs. */}
          {canManage ? null : (
            <Button
              variant="link"
              size="inline-xs"
              leadingIcon={AiBrain01Icon}
              onClick={onReadSoul}
            >
              Read {expert.name}&apos;s Soul
            </Button>
          )}
        </div>
        {hasFailed ? (
          <div role="alert" className="flex flex-wrap items-center gap-3">
            <Text variant="small" tone="muted">
              Couldn&apos;t load who manages {nameInSentence(team.name)}&apos;s
              experts.
            </Text>
            <Button variant="secondary" size="small" onClick={retry}>
              Try again
            </Button>
          </div>
        ) : null}
      </div>
      {onOpenTab ? (
        <>
          <div className="grid gap-3 sm:grid-cols-3">
            <RoutinesTile
              expert={expert}
              onOpen={() => onOpenTab("routines")}
            />
            <RunsTile expert={expert} onOpenTab={onOpenTab} />
            <StatTile
              label="Spent this week"
              icon={CoinsDollarIcon}
              {...describeSpentTile(expert.budgets, limitsUsed)}
              onOpen={() => onOpenTab("limits")}
            />
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <LatestRuns expert={expert} onOpenTab={onOpenTab} />
            <WorksWith
              expert={expert}
              orgName={orgName}
              teamName={team.name}
              onOpenTab={onOpenTab}
            />
          </div>
        </>
      ) : null}
    </div>
  );
}

interface TileProps {
  expert: TeamExpert;
  onOpen: () => void;
}

function RoutinesTile({ expert, onOpen }: TileProps) {
  const { routines, isError } = useTeamRoutines(expert);
  const { stoppedPlan, orgName } = useOrgWork(expert.organization_id);
  const { value, detail, isWarning } = routines
    ? describeRoutineTile({
        routines,
        nothingRuns: sayNothingRuns(expert, stoppedPlan, orgName),
      })
    : {
        value: null,
        detail: isError ? "Couldn't load" : undefined,
        isWarning: false,
      };
  return (
    <StatTile
      label="Routines"
      icon={RepeatIcon}
      value={value}
      detail={detail}
      isWarning={isWarning}
      isLoading={routines === null && !isError}
      onOpen={onOpen}
    />
  );
}

// On a phone two lines of it, and a tap for the rest.
function OwnWords({ text }: { text: string }) {
  const isPhone = useBreakpoint() === "base";
  const [isWhole, setIsWhole] = useState(false);
  const words = (
    <Text
      variant="body-md"
      tone="secondary"
      className={isPhone && !isWhole ? "line-clamp-2" : undefined}
    >
      {text}
    </Text>
  );
  if (!isPhone) return words;
  return (
    <button
      type="button"
      aria-expanded={isWhole}
      onClick={() => setIsWhole(!isWhole)}
      className="rounded-md text-left outline-none focus-visible:ring-2 focus-visible:ring-focus"
    >
      {words}
    </button>
  );
}
