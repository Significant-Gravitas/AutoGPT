"use client";

import { useState } from "react";

import {
  useGetV2ListWorkspaces,
  usePatchV2UpdateWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import type { UpdateTeamRequest } from "@/app/api/__generated__/models/updateTeamRequest";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

import { teamNameProblem } from "../../helpers";
import { useRefreshTeams } from "../../useRefreshTeams";
import type { JoinPolicy } from "../JoinPolicyChoice/JoinPolicyChoice";

export type ExpertManagers = "ADMINS" | "MEMBERS";

interface Args {
  orgID: string;
  team: TeamResponse;
  onClose: () => void;
}

/** Whether the server refused the name: another team has it, one this person
 *  may not see among them, or it is General's. With more changes in the
 *  request, only its sentence says which one it refused. */
function isNameRefused(error: ApiError, changes: UpdateTeamRequest) {
  if (!changes.name || error.status !== 400) return false;
  return (
    Object.keys(changes).length === 1 || /\b(name|called)\b/.test(error.message)
  );
}

export function useTeamSettings({ orgID, team, onClose }: Args) {
  // The team as it was when the dialog opened: a later read of it must not turn
  // what nobody touched here into a change.
  const [saved] = useState({
    name: team.name,
    purpose: team.description ?? "",
    joinPolicy: (team.join_policy === "OPEN"
      ? "OPEN"
      : "PRIVATE") as JoinPolicy,
    expertManagers: (team.expert_managers ?? "ADMINS") as ExpertManagers,
  });
  const [values, setValues] = useState(saved);
  const [question, setQuestion] = useState<
    "private" | "open" | "discard" | null
  >(null);
  const [refusal, setRefusal] = useState<string | null>(null);
  const refreshTeams = useRefreshTeams(orgID);

  const { data: teams } = useGetV2ListWorkspaces(orgID, undefined, {
    query: { select: okData },
  });
  // Managing a team is an organization-level action: the route reads the team
  // from the URL, and a team header would require being in the team.
  const { mutateAsync: updateTeam, isPending: isSaving } =
    usePatchV2UpdateWorkspace({ request: getTenantRequestInit(orgID, null) });

  const name = values.name.trim();
  const purpose = values.purpose.trim();
  // Only what changed is sent, so a purpose the server hid is never emptied.
  const changes: UpdateTeamRequest = {
    ...(name !== saved.name.trim() && { name }),
    ...(purpose !== saved.purpose.trim() && { description: purpose }),
    ...(values.joinPolicy !== saved.joinPolicy && {
      join_policy: values.joinPolicy,
    }),
    ...(values.expertManagers !== saved.expertManagers && {
      expert_managers: values.expertManagers,
    }),
  };
  const isChanged = Object.keys(changes).length > 0;
  const nameError =
    refusal ??
    (changes.name ? teamNameProblem(name, teams ?? [], team.id) : null);

  async function save() {
    setQuestion(null);
    try {
      await updateTeam({ orgId: orgID, wsId: team.id, data: changes });
    } catch (error) {
      if (error instanceof ApiError && isNameRefused(error, changes)) {
        setRefusal(error.message);
        return;
      }
      toast({
        title: "Failed to update team",
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
      return;
    }
    toast({ title: "Team updated", variant: "success" });
    onClose();
    await refreshTeams(team.id);
  }

  return {
    values,
    setName: (next: string) => {
      setRefusal(null);
      setValues((current) => ({ ...current, name: next }));
    },
    setPurpose: (next: string) =>
      setValues((current) => ({ ...current, purpose: next })),
    setJoinPolicy: (next: JoinPolicy) =>
      setValues((current) => ({ ...current, joinPolicy: next })),
    setExpertManagers: (next: ExpertManagers) =>
      setValues((current) => ({ ...current, expertManagers: next })),
    nameError,
    canSave: isChanged && name !== "" && !nameError,
    isSaving,
    question,
    keepEditing: () => setQuestion(null),
    // To going private and to opening up: the answer is no.
    keepJoinPolicy: () => {
      setQuestion(null);
      setValues((current) => ({ ...current, joinPolicy: saved.joinPolicy }));
    },
    handleSave: () => {
      if (changes.join_policy === "PRIVATE") setQuestion("private");
      else if (changes.join_policy === "OPEN") setQuestion("open");
      else void save();
    },
    save,
    close: () => {
      if (isSaving) return;
      if (question) setQuestion(null);
      else if (isChanged) setQuestion("discard");
      else onClose();
    },
    discard: onClose,
  };
}
