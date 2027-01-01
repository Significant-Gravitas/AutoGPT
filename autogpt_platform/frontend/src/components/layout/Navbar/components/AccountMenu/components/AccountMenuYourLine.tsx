import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import type { Person } from "../../OrganizationSwitcher/helpers";
import { InitialAvatar } from "./InitialAvatar";

interface Props {
  person: Person;
  email?: string;
}

/** Whose the rows under it are: the person's, not the organization's. */
export function AccountMenuYourLine({ person, email }: Props) {
  const line = [person.name, email].filter(Boolean).join(" · ");
  return (
    <div className="flex items-center gap-2 px-5 pt-2 pb-1">
      <InitialAvatar
        src={person.avatarSrc}
        name={person.name}
        username={person.handle}
        className="size-4.5"
      />
      {line ? (
        <Text
          as="span"
          variant="small"
          tone="secondary"
          className="truncate"
          data-testid="account-menu-your-line"
        >
          {line}
        </Text>
      ) : (
        <Skeleton className="h-3 w-40" />
      )}
    </div>
  );
}
