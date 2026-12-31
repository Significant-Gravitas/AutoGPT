"use client";

import { useState } from "react";

import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaceMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { firstName, joinNames } from "../../people";
import { useRefreshTeams } from "../../useRefreshTeams";
import { addPeople } from "./addPeople";

interface Args {
  orgID: string;
  team: TeamResponse;
  onClose: () => void;
}

export function useAddPeople({ orgID, team, onClose }: Args) {
  const { user } = useAuth();
  const refreshTeams = useRefreshTeams(orgID);
  const [tickedIDs, setTicked] = useState<string[]>([]);
  const [failed, setFailed] = useState<string[]>([]);
  const [problem, setProblem] = useState<string | null>(null);
  const [isAdding, setIsAdding] = useState(false);

  const everyone = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });
  const members = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });
  const inTeam = new Set(members.data?.map((member) => member.user_id));
  // Joining is how someone adds themselves, so they are never in the list.
  const people = (everyone.data ?? []).filter(
    (person) => person.user_id !== user?.id && !inTeam.has(person.user_id),
  );
  // Somebody ticked may have got in another way since.
  const ticked = tickedIDs.filter((id) =>
    people.some((person) => person.user_id === id),
  );

  async function handleAdd() {
    const picked = people.filter((person) => ticked.includes(person.user_id));
    setIsAdding(true);
    let left: typeof picked;
    try {
      left = await addPeople({ orgID, teamID: team.id, people: picked });
      await refreshTeams(team.id);
    } finally {
      setIsAdding(false);
    }
    if (!left.length) {
      toast({
        title:
          picked.length === 1
            ? `Added ${firstName(picked[0])}`
            : `Added ${picked.length} people`,
        variant: "success",
      });
      onClose();
      return;
    }
    const added = picked.filter((person) => !left.includes(person));
    const isIn =
      added.length === 1
        ? ` ${firstName(added[0])} is in.`
        : added.length
          ? " The others are in."
          : "";
    setProblem(`${joinNames(left.map(firstName))} couldn't be added.${isIn}`);
    setFailed(left.map((person) => person.user_id));
    setTicked(left.map((person) => person.user_id));
  }

  return {
    people,
    ticked,
    setTicked,
    failed,
    problem,
    isAdding,
    handleAdd,
    isLoading: everyone.isLoading || members.isLoading,
    isError: everyone.isError || members.isError,
    refetch: () => {
      void everyone.refetch();
      void members.refetch();
    },
  };
}
