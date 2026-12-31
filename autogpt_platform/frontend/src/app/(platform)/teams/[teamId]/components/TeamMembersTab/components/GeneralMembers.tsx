"use client";

import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import NextLink from "next/link";

import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { GENERAL_ROWS_SHOWN, orgRole, sortByOrgRole } from "../helpers";
import { MemberRow } from "./MemberRow";

const ORG_MEMBERS_HREF = "/settings/organization?tab=members";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  userID: string | null;
}

/** General's members are the organization's, and are looked after there. */
export function GeneralMembers({ orgID, orgName, team, userID }: Props) {
  const { data, isLoading, isError, refetch } = useGetV2ListOrganizationMembers(
    orgID,
    { query: { select: okData } },
  );
  const members = sortByOrgRole(data ?? [], userID);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col items-start gap-1">
        <Text variant="body" tone="secondary">
          Everyone at {orgName} is in {team.name}, so nobody joins or leaves it
          by itself. People come and go with {orgName}.
        </Text>
        <Link href={ORG_MEMBERS_HREF} className="inline-flex items-center">
          {orgName}&apos;s members
          <Icon icon={ArrowRight01Icon} size={14} className="ml-1" />
        </Link>
      </div>
      {isError ? (
        <ErrorCard
          context="members"
          responseError={{
            message: `We couldn't load ${team.name}'s members.`,
          }}
          onRetry={() => void refetch()}
        />
      ) : isLoading ? (
        <Skeleton className="h-40 w-full" />
      ) : (
        <ul className="flex flex-col divide-y divide-separator overflow-hidden rounded-lg border border-separator bg-surface">
          {members.slice(0, GENERAL_ROWS_SHOWN).map((member) => (
            <MemberRow
              key={member.user_id}
              member={member}
              isYou={member.user_id === userID}
              detail={orgRole(member)}
            />
          ))}
          {members.length > GENERAL_ROWS_SHOWN ? (
            <li>
              <NextLink
                href={ORG_MEMBERS_HREF}
                className="flex items-center gap-3 px-4 py-3 transition-colors duration-fast hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:outline-none"
              >
                <Text
                  as="span"
                  variant="body"
                  weight="medium"
                  tone="secondary"
                  className="min-w-0 flex-1"
                >
                  All {members.length}, in {orgName}&apos;s members
                </Text>
                <Icon icon={ArrowRight01Icon} size={16} tone="muted" />
              </NextLink>
            </li>
          ) : null}
        </ul>
      )}
    </div>
  );
}
