"use client";

import { useId, useState } from "react";

import { usePatchV2UpdateWorkspaceMemberRole } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useNowMinute } from "@/hooks/useNowMinute";
import { cn } from "@/lib/utils";

import { formatDay, teamInSentence } from "../../../helpers";
import { firstName, personName } from "../../../people";
import { useRefreshTeams } from "../../../useRefreshTeams";
import { useTeamRights } from "../../../useTeamRights";
import { RadioMark } from "../../JoinPolicyChoice/JoinPolicyChoice";
import { PersonInitials } from "../../PersonInitials/PersonInitials";
import { sortCandidates } from "../helpers";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  members: TeamMemberResponse[];
  stay: string;
  onStay: () => void;
  onBusy: (isBusy: boolean) => void;
}

/** A team's only team admin makes somebody else one. The members then read
 *  back with two, and the dialog goes on to leaving. */
export function NextTeamAdmin({
  orgID,
  orgName,
  team,
  members,
  stay,
  onStay,
  onBusy,
}: Props) {
  const id = useId();
  const now = useNowMinute();
  const refreshTeams = useRefreshTeams(orgID);
  const { ownerID } = useTeamRights(orgID);
  const candidates = sortCandidates(members, ownerID);
  const [pickedID, setPickedID] = useState<string | null>(null);
  const picked =
    candidates.find((member) => member.user_id === pickedID) ?? candidates[0];
  const [isSaving, setIsSaving] = useState(false);
  const { mutateAsync: updateRole } = usePatchV2UpdateWorkspaceMemberRole({
    request: getTenantRequestInit(orgID, null),
  });
  const teamName = teamInSentence(team.name);

  async function handleMakeAdmin() {
    setIsSaving(true);
    onBusy(true);
    try {
      await updateRole({
        orgId: orgID,
        wsId: team.id,
        uid: picked.user_id,
        data: { is_admin: true },
      });
      toast({
        title: `${firstName(picked)} is now a team admin`,
        variant: "success",
      });
      await refreshTeams(team.id);
    } catch (error) {
      toast({
        title: `Couldn't make ${firstName(picked)} a team admin`,
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
    } finally {
      setIsSaving(false);
      onBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <Text variant="body" tone="secondary">
        You&apos;re {teamName}&apos;s only team admin, and a team needs one.
        Pick someone, then you can leave.
      </Text>
      <div
        role="radiogroup"
        aria-label={`Who is ${teamName}'s next team admin?`}
        className="flex max-h-[22rem] flex-col gap-2 overflow-y-auto"
      >
        {candidates.map((member) => {
          const isOn = member === picked;
          return (
            <label
              key={member.user_id}
              className={cn(
                "flex cursor-pointer items-center gap-3 rounded-lg border p-3 has-focus-visible:ring-1 has-focus-visible:ring-focus",
                isOn ? "border-border-strong" : "border-separator",
              )}
            >
              <input
                type="radio"
                name={id}
                checked={isOn}
                onChange={() => setPickedID(member.user_id)}
                aria-label={personName(member)}
                disabled={isSaving}
                className="sr-only"
              />
              <RadioMark isOn={isOn} />
              <PersonInitials person={member} />
              <span className="flex min-w-0 flex-1 flex-col">
                <Text
                  as="span"
                  variant="body"
                  weight="medium"
                  className="truncate"
                >
                  {personName(member)}
                </Text>
                <Text as="span" variant="small" tone="muted">
                  {member.user_id === ownerID
                    ? `Owner of ${orgName}`
                    : `In ${teamName} since ${formatDay(member.joined_at, now)}`}
                </Text>
              </span>
            </label>
          );
        })}
      </div>
      <div className="flex flex-col-reverse gap-2 pt-2 lg:flex-row lg:justify-end lg:gap-3">
        <Button
          variant="secondary"
          size="small"
          disabled={isSaving}
          onClick={onStay}
        >
          {stay}
        </Button>
        <Button
          size="small"
          loading={isSaving}
          onClick={() => void handleMakeAdmin()}
        >
          Make {firstName(picked)} a team admin
        </Button>
      </div>
    </div>
  );
}
