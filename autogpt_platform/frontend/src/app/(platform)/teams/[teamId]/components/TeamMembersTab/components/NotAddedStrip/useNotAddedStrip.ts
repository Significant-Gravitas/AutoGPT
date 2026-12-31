"use client";

import { useEffect, useState } from "react";

import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import { okData } from "@/app/api/helpers";

import { addPeople } from "../../../../../components/AddPeopleDialog/addPeople";
import { useNotAddedStore } from "../../../../../notAddedStore";
import { useRefreshTeams } from "../../../../../useRefreshTeams";

interface Args {
  orgID: string;
  teamID: string;
  members: TeamMemberResponse[];
}

export function useNotAddedStrip({ orgID, teamID, members }: Args) {
  const refreshTeams = useRefreshTeams(orgID);
  const entry = useNotAddedStore((state) => state.notAdded[teamID]);
  const setNotAdded = useNotAddedStore((state) => state.setNotAdded);
  const [isTrying, setIsTrying] = useState(false);
  const [hasFailedAgain, setHasFailedAgain] = useState(false);
  const { data: everyone } = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData, enabled: !!entry?.people.length },
  });

  const picked = entry?.people ?? [];
  const inTeam = picked.filter((person) => isAmong(members, person.user_id));
  const gone = everyone
    ? picked.filter((person) => !isAmong(everyone, person.user_id))
    : [];
  const missing = picked.filter(
    (person) => !inTeam.includes(person) && !gone.includes(person),
  );
  // Whoever left the organization can't be one of the team's members.
  const total = (entry?.total ?? 0) - gone.length;
  const isOutdated = missing.length < picked.length;

  // Kept, so that nobody who got in another way is missing again once they
  // are removed.
  useEffect(() => {
    if (isOutdated) setNotAdded(teamID, { people: missing, total });
  });

  async function tryAgain() {
    setIsTrying(true);
    const left = await addPeople({ orgID, teamID, people: missing });
    await refreshTeams(teamID);
    // Meanwhile the note may have been put away, on this page or a later visit.
    const noted = useNotAddedStore.getState().notAdded[teamID]?.people ?? [];
    const still = left.filter((person) => isAmong(noted, person.user_id));
    setNotAdded(teamID, { people: still, total });
    setHasFailedAgain(still.length > 0);
    setIsTrying(false);
  }

  return {
    missing,
    total,
    isTrying,
    hasFailedAgain,
    tryAgain,
    dismiss: () => setNotAdded(teamID, { people: [], total }),
  };
}

function isAmong(people: { user_id: string }[], userID: string) {
  return people.some((person) => person.user_id === userID);
}
