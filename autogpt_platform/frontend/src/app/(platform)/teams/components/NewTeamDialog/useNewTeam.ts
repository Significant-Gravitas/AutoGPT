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
import type { TeamRefusal } from "@/app/api/__generated__/models/teamRefusal";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/api-error";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { addMemberTeam } from "@/services/org-team/member-teams";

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

const NAME_TAKEN: TeamRefusal["code"] = "team_name_taken";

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
  // Read already: that is how the page knows the person may make a team. A
  // later read that fails leaves them here.
  const { data: everyone } = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });
  const people = (everyone ?? []).filter(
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
      // Somebody took the name meanwhile.
      if (error instanceof ApiError && error.response?.code === NAME_TAKEN) {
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
    // In the sidebar and the pickers even if the teams can't be read again.
    addMemberTeam(orgID, team);
    const picked = people.filter((person) => ticked.includes(person.user_id));
    const left = await addPeople({ orgID, teamID: team.id, people: picked });
    setNotAdded(team.id, {
      people: left,
      added: picked.length - left.length + 1,
      total: picked.length + 1,
    });
    if (!left.length) {
      toast({
        title: `${team.name} is ready`,
        description: describeReady(picked),
        variant: "success",
      });
    }
    await refreshTeams(team.id, { untilListed: true });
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
    ticked,
    setTicked,
    isCreating,
    create,
  };
}
