import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import type { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { whoCanRenew } from "../../../PlanContact/owner-message";
import { roleName } from "../../member-words";

const HEADING = "Who can renew it";

interface Props {
  people: ReturnType<typeof useOrgPeople>;
}

export function WhoCanRenew({ people }: Props) {
  const { members, isLoading, isError, refetch } = people;
  return (
    <div className="flex flex-col gap-3">
      <Text variant="small" tone="muted" as="h3">
        {HEADING}
      </Text>
      {isLoading ? (
        <Skeleton className="h-10 w-full max-w-md" />
      ) : isError && members.length === 0 ? (
        <div className="flex flex-col items-start gap-0.5">
          <Text variant="body">Couldn&apos;t load</Text>
          <Button
            variant="link"
            size="inline-xs"
            onClick={() => void refetch()}
          >
            Try again
          </Button>
        </div>
      ) : (
        <ul
          aria-label={HEADING}
          className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-3"
        >
          {whoCanRenew(members).map((member) => (
            <li
              key={member.user_id}
              className="flex min-w-0 items-center gap-2.5"
            >
              <Avatar className="h-8 w-8">
                <AvatarFallback>{member.name || member.email}</AvatarFallback>
              </Avatar>
              <span className="flex min-w-0 flex-col">
                <Text
                  variant="body"
                  weight="medium"
                  as="span"
                  className="truncate"
                >
                  {member.name || member.email}
                </Text>
                <Text variant="small" tone="secondary" as="span">
                  {roleName(member)}
                </Text>
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
