import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Button } from "@/components/atoms/Button/Button";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { getBuilderHref } from "@/services/org-team/builder";
import type { Team } from "@/services/org-team/store";
import { formatDayInSentence } from "@/lib/utils/time";
import { GrantCapability } from "@/services/org-team/grants";

import { listEarlierDays } from "../../../earlierDays";
import { capabilityLabel } from "../../../helpers";
import { describeKept } from "../../../keptVersion";
import { failureWords, type ShareActions } from "../useShareActions";
import { ChangesSent } from "./ChangesSent";
import { JustShared } from "./JustShared";
import { SharedTeamRow, SharedTeamWords } from "./SharedTeamRow";
import { TeamTerms } from "./TeamTerms/TeamTerms";
import { UndoStop } from "./UndoStop";

interface Props {
  grant: GrantResponse;
  isStopped: boolean;
  since: Date;
  /** Null for a private team the person can't see. */
  team: Team | null;
  versions: GraphModel[];
  members: OrgMemberResponse[];
  organizationName: string;
  mayShare: boolean;
  whoCanShareAgain: string | null;
  actions: ShareActions;
}

/** A team that has the workflow, or lost it since the box opened. */
export function GrantRow({
  grant,
  isStopped,
  since,
  team,
  versions,
  members,
  organizationName,
  mayShare,
  whoCanShareAgain,
  actions,
}: Props) {
  const now = new Date();
  const teamId = grant.principal_id;
  const names = {
    atStart: team?.name ?? "This team",
    inside: team?.name ?? "this team",
  };
  const size = team && formatTeamSize(team, organizationName);
  const isBusy = actions.busyTeamId === teamId;
  const isDisabled = actions.busyTeamId !== null;
  const failure = failureWords(actions.failure, grant, isStopped);

  if (isStopped) {
    return (
      <SharedTeamRow
        team={team}
        detail={joined("No longer has this workflow", whoCanShareAgain)}
        isGone
        failure={failure}
        action={
          mayShare ? (
            <UndoStop
              teamName={names.inside}
              isBusy={isBusy}
              isDisabled={isDisabled}
              onUndo={() => actions.shareAgain(grant)}
            />
          ) : null
        }
      />
    );
  }

  if (!mayShare) {
    return (
      <SharedTeamRow
        team={team}
        detail={joined(size, capabilityLabel(grant.capability).toLowerCase())}
        failure={failure}
        action={
          <Button
            variant="ghost"
            size="row"
            tone="secondary"
            loading={isBusy}
            disabled={isDisabled}
            aria-label={`Stop sharing with ${names.inside}`}
            onClick={() => actions.stop(grant)}
          >
            Stop sharing
          </Button>
        }
      />
    );
  }

  const terms = { ...grant, created_at: since };
  const kept = describeKept(terms, versions, now);
  const sentFrom = actions.sentFrom(grant);
  const isJustShared = actions.justSharedIds.includes(teamId);
  const day = formatDayInSentence(since, now);
  const shared = /^\w+$/.test(day) ? `shared ${day}` : `shared on ${day}`;

  return (
    <SharedTeamRow
      team={team}
      detail={joined(size, kept.words)}
      failure={failure}
      action={
        <TeamTerms
          head={<SharedTeamWords team={team} detail={joined(size, shared)} />}
          names={names}
          capability={grant.capability}
          kept={kept}
          earlier={listEarlierDays({ terms, versions, members, now })}
          isBusy={isBusy}
          isDisabled={isDisabled}
          onChangeLevel={(level) => actions.changeLevel(grant, level)}
          onChangeKept={(every) => actions.changeKept(grant, every)}
          onSendChanges={() => actions.sendChanges(grant)}
          onPutBack={(day, teamName) => actions.putBack(grant, day, teamName)}
          onStop={() => actions.stop(grant)}
        />
      }
    >
      {isJustShared && sentFrom === null ? (
        <JustShared
          teamName={names.atStart}
          canRun={grant.capability === GrantCapability.Execute}
          href={getBuilderHref({
            graphId: grant.agent_graph_id,
            graphVersion: grant.follow_latest
              ? null
              : grant.agent_graph_version,
            organizationId: grant.org_id,
            teamId,
          })}
          isDisabled={isDisabled}
          onUndo={() => actions.undoShare(grant)}
        />
      ) : null}
      {sentFrom !== null ? (
        <ChangesSent
          teamName={names.atStart}
          isDisabled={isDisabled}
          onUndo={() => actions.takeChangesBack(grant, sentFrom)}
        />
      ) : null}
    </SharedTeamRow>
  );
}

function joined(...parts: (string | null)[]) {
  return parts.filter(Boolean).join(" · ");
}
