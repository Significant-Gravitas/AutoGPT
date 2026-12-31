import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { isPrivateTeam } from "@/components/molecules/TeamRow/helpers";
import { JUST_YOU } from "@/services/experts/hire-target";
import type { Team } from "@/services/org-team/store";
import { SquareLock01Icon } from "@hugeicons/core-free-icons";
import { OwnPicture } from "./OwnPicture";
import type { HiringTeam } from "./useHiringTeams";

/** What the field's chip says for one who is ticked. */
export function describeChip(id: string, hiringTeams: HiringTeam[]) {
  if (id === JUST_YOU) {
    return {
      label: "Just you",
      content: (
        <>
          <OwnPicture size="chip" />
          Just you
        </>
      ),
    };
  }
  const team = hiringTeams.find((option) => option.team.id === id)?.team;
  if (!team) return { label: "" };
  return { label: team.name, content: <TeamChip team={team} /> };
}

function TeamChip({ team }: { team: Team }) {
  return (
    <>
      <TeamTile
        teamId={team.id}
        name={team.name}
        isDefault={team.isDefault}
        size="row"
      />
      <bdi className="min-w-0 truncate">{team.name}</bdi>
      {isPrivateTeam(team) ? (
        <Icon
          icon={SquareLock01Icon}
          size={12}
          tone="secondary"
          className="shrink-0"
        />
      ) : null}
    </>
  );
}
