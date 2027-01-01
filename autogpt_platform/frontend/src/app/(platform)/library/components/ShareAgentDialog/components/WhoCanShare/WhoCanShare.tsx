"use client";

import { Link01Icon, Tick02Icon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import { Avatar, AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { getBuilderHref } from "@/services/org-team/builder";
import type { Team } from "@/services/org-team/store";

import { organizationPossessive } from "../../helpers";
import { useCopyLink } from "../../useCopyLink";
import { headline, whoCanShare } from "./helpers";

interface Props {
  orgId: string;
  graphId: string;
  /** The team the workflow belongs to. */
  team: Team;
  /** Null when they can't be read: without them an owner or admin in the team
   *  would be left out, and the rest look like everyone. */
  orgMembers: OrgMemberResponse[] | null;
  isLoadingOrgMembers: boolean;
  makerId: string | null;
  organizationName: string;
}

/** For someone the server lets neither share it nor see who has it. */
export function WhoCanShare({
  orgId,
  graphId,
  team,
  orgMembers,
  isLoadingOrgMembers,
  makerId,
  organizationName,
}: Props) {
  const { isCopied, copyLink } = useCopyLink();
  const {
    data: teamMembers,
    isLoading,
    isError,
  } = useGetV2ListWorkspaceMembers(orgId, team.id, {
    query: {
      select: (res) => res.data as TeamMemberResponse[],
      retry: false,
    },
  });
  const canName = orgMembers !== null && teamMembers !== undefined && !isError;
  const sharers = canName
    ? whoCanShare({
        team,
        teamMembers,
        orgMembers,
        makerId,
        organizationName,
      })
    : [];

  if (isLoading || isLoadingOrgMembers)
    return <Skeleton className="h-32 w-full" />;

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-1">
        <Text variant="large" weight="medium" as="h3" className="break-words">
          {sharers.length > 0
            ? headline(sharers)
            : `A team admin of ${team.name} can share this, and ${organizationPossessive(organizationName)} owner and admins in that team`}
        </Text>
        <Text variant="body" tone="secondary" className="break-words">
          It is {team.name}&apos;s workflow, so they choose which other teams
          get it.
        </Text>
      </div>
      {sharers.length > 0 ? (
        <ul className="flex flex-col divide-y divide-separator rounded-2xl border border-border-base">
          {sharers.map((sharer) => (
            <li
              key={sharer.userId}
              className="flex items-center gap-3 px-3 py-2.5"
            >
              <Avatar className="size-8" aria-hidden>
                <AvatarFallback size={32}>{sharer.name}</AvatarFallback>
              </Avatar>
              <div className="min-w-0 flex-1">
                <Text variant="body" weight="medium" className="break-words">
                  <bdi>{sharer.name}</bdi>
                </Text>
                <Text variant="small" tone="muted" className="break-words">
                  {sharer.why}
                </Text>
              </div>
            </li>
          ))}
        </ul>
      ) : null}
      <div className="flex justify-end">
        <Button
          leadingIcon={isCopied ? Tick02Icon : Link01Icon}
          onClick={() =>
            copyLink(
              getBuilderHref({
                graphId,
                organizationId: orgId,
                teamId: team.id,
              }),
            )
          }
          className="max-md:w-full"
        >
          {isCopied ? "Link copied" : "Copy a link to send them"}
        </Button>
      </div>
    </div>
  );
}
