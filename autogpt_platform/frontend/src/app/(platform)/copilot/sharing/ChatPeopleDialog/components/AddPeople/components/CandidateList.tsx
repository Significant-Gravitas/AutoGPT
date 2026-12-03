import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { personLabel } from "../../../../helpers";
import { errorText } from "../../../helpers";

interface Props {
  candidates: OrgMemberResponse[];
  isLoading: boolean;
  error: unknown;
  selected: string[];
  onToggle: (userId: string) => void;
}

export function CandidateList({
  candidates,
  isLoading,
  error,
  selected,
  onToggle,
}: Props) {
  if (isLoading) return <Skeleton className="h-16 w-full" />;
  if (error) {
    return (
      <Text variant="small" tone="error">
        Couldn&apos;t load your organization&apos;s people. {errorText(error)}
      </Text>
    );
  }
  if (candidates.length === 0) {
    return (
      <Text variant="small" tone="muted">
        No one else in this organization can be added.
      </Text>
    );
  }

  return (
    <ul
      aria-label="People you can add"
      className="flex max-h-56 flex-col gap-1 overflow-y-auto"
    >
      {candidates.map((member) => {
        const id = `add-person-${member.user_id}`;
        const name = personLabel(member);
        return (
          <li key={member.user_id} className="flex items-center gap-3 py-1">
            <Checkbox
              id={id}
              aria-label={member.name ? `${name}, ${member.email}` : name}
              checked={selected.includes(member.user_id)}
              onCheckedChange={() => onToggle(member.user_id)}
            />
            <label
              htmlFor={id}
              className="flex min-w-0 cursor-pointer flex-col"
            >
              <Text variant="body" as="span" className="truncate">
                {name}
              </Text>
              {member.name && (
                <Text
                  variant="small"
                  as="span"
                  tone="muted"
                  className="truncate"
                >
                  {member.email}
                </Text>
              )}
            </label>
          </li>
        );
      })}
    </ul>
  );
}
