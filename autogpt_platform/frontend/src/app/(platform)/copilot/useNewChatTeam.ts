import { useState } from "react";
import { CreateSurface } from "@/components/contextual/TeamPicker/helpers";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  FIRST_VISIT_PLACE,
  getFirstVisitTeamID,
  hasPickedPlace,
} from "./helpers/firstVisitPlace";

// The team Home starts a new chat in: the last one picked here in this
// organization, or `FIRST_VISIT_PLACE` for someone who never picked.
export function useNewChatTeam() {
  const selection = useCreateTeamSelection(CreateSurface.Copilot);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const teams = useOrgTeamStore((state) => state.teams);
  const [pickedInOrgID, setPickedInOrgID] = useState<string | null>(null);

  const isFirstVisit =
    selection.hasTeams &&
    pickedInOrgID !== activeOrgID &&
    !hasPickedPlace(activeOrgID);

  function setTeamId(teamID: string | null) {
    setPickedInOrgID(activeOrgID);
    selection.setTeamId(teamID);
  }

  return {
    ...selection,
    teamId: isFirstVisit
      ? getFirstVisitTeamID(teams, FIRST_VISIT_PLACE)
      : selection.teamId,
    setTeamId,
  };
}
