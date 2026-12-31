"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaces,
  usePostV2CreateWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

import { getTeamHref, teamNameProblem } from "../../helpers";
import { useNotAddedStore } from "../../notAddedStore";
import { firstName, joinNames } from "../../people";
import { useRefreshTeams } from "../../useRefreshTeams";
import { addPeople } from "../AddPeopleDialog/addPeople";
import type { JoinPolicy } from "../JoinPolicyChoice/JoinPolicyChoice";

interface Args {
  orgID: string;
  startingName: string;
  onClose: () => void;
}

function describeReady(added: OrgMemberResponse[]) {
  if (!added.length) return undefined;
  return added.length > 3
    ? `${added.length} people can open it now.`
    : `${joinNames(added.map(firstName))} can open it now.`;
}

export function useNewTeam({ orgID, startingName, onClose }: Args) {
  const router = useRouter();
  const { user } = useAuth();
  const refreshTeams = useRefreshTeams(orgID);
  const setNotAdded = useNotAddedStore((state) => state.setNotAdded);
  const [step, setStep] = useState<"team" | "people">("team");
  const [name, setName] = useState(startingName);
  const [purpose, setPurpose] = useState("");
  const [joinPolicy, setJoinPolicy] = useState<JoinPolicy>("OPEN");
  const [tickedIDs, setTicked] = useState<string[]>([]);
  const [refusal, setRefusal] = useState<string | null>(null);
  const [isCreating, setIsCreating] = useState(false);

  const { data: teams } = useGetV2ListWorkspaces(orgID, undefined, {
    query: { select: okData },
  });
  const everyone = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });
  const people = (everyone.data ?? []).filter(
    (person) => person.user_id !== user?.id,
  );
  // Somebody ticked may have left the organization since.
  const ticked = tickedIDs.filter((id) =>
    people.some((person) => person.user_id === id),
  );
  const { mutateAsync: createTeam } = usePostV2CreateWorkspace({
    request: getTenantRequestInit(orgID, null),
  });

  const teamName = name.trim();
  const nameError =
    refusal ?? (teamName ? teamNameProblem(teamName, teams ?? []) : null);

  async function makeTeam() {
    try {
      const response = await createTeam({
        orgId: orgID,
        data: {
          name: teamName,
          description: purpose.trim() || null,
          join_policy: joinPolicy,
        },
      });
      return okData(response) ?? null;
    } catch (error) {
      // The server refuses a name that was taken meanwhile.
      if (error instanceof ApiError && error.status === 400) {
        setRefusal(error.message);
        setStep("team");
        return null;
      }
      toast({
        title: "Failed to create team",
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
      return null;
    }
  }

  async function create() {
    setIsCreating(true);
    const team = await makeTeam();
    if (!team) {
      setIsCreating(false);
      return;
    }
    const picked = people.filter((person) => ticked.includes(person.user_id));
    const left = await addPeople({ orgID, teamID: team.id, people: picked });
    setNotAdded(team.id, left);
    if (!left.length) {
      toast({
        title: `${team.name} is ready`,
        description: describeReady(picked),
        variant: "success",
      });
    }
    await refreshTeams(team.id);
    onClose();
    router.push(`${getTeamHref(team.id)}?tab=members`);
  }

  return {
    step,
    goToPeople: () => setStep("people"),
    goBack: () => setStep("team"),
    name,
    setName: (next: string) => {
      setRefusal(null);
      setName(next);
    },
    teamName,
    nameError,
    canGoOn: teamName !== "" && !nameError,
    purpose,
    setPurpose,
    joinPolicy,
    setJoinPolicy,
    people,
    isLoadingPeople: everyone.isLoading,
    isPeopleError: everyone.isError,
    refetchPeople: everyone.refetch,
    ticked,
    setTicked,
    isCreating,
    create,
  };
}
