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
  const keepNotAdded = useNotAddedStore((state) => state.keepNotAdded);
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
  const isOutdated = missing.length < picked.length;

  // Kept, so that nobody who got in another way is missing again once they
  // are removed.
  useEffect(() => {
    if (isOutdated) keepNotAdded(teamID, missing);
  });

  async function tryAgain() {
    setIsTrying(true);
    const left = await addPeople({ orgID, teamID, people: missing });
    await refreshTeams(teamID);
    // Meanwhile the note may have been put away, on this page or a later visit.
    const noted = useNotAddedStore.getState().notAdded[teamID]?.people ?? [];
    const still = left.filter((person) => isAmong(noted, person.user_id));
    keepNotAdded(teamID, still);
    setHasFailedAgain(still.length > 0);
    setIsTrying(false);
  }

  return {
    missing,
    added: entry?.added ?? 0,
    total: entry?.total ?? 0,
    isTrying,
    hasFailedAgain,
    tryAgain,
    dismiss: () => keepNotAdded(teamID, []),
  };
}

function isAmong(people: { user_id: string }[], userID: string) {
  return people.some((person) => person.user_id === userID);
}
