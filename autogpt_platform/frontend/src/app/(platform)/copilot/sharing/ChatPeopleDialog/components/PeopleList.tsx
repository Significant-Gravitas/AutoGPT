import type { ChatParticipantsResponse } from "@/app/api/__generated__/models/chatParticipantsResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { personLabel } from "../../helpers";
import { errorText } from "../helpers";

interface Props {
  people: ChatParticipantsResponse | undefined;
  isLoading: boolean;
  loadError: unknown;
  currentUserId: string | null;
  isCreator: boolean;
  removingUserId: string | null;
  onRemove: (userId: string) => void;
}

export function PeopleList({
  people,
  isLoading,
  loadError,
  currentUserId,
  isCreator,
  removingUserId,
  onRemove,
}: Props) {
  if (isLoading) return <Skeleton className="h-12 w-full" />;
  if (loadError || !people) {
    return (
      <Text variant="small" tone="error">
        Couldn&apos;t load the people in this chat. {errorText(loadError)}
      </Text>
    );
  }
  if (people.participants.length === 0) {
    return (
      <Text variant="body" tone="secondary">
        Only you can see this chat so far.
      </Text>
    );
  }

  return (
    <ul
      aria-label="People in this chat"
      className="flex flex-col divide-y divide-separator"
    >
      {people.participants.map((person) => {
        const name = personLabel(person);
        const isYou = person.user_id === currentUserId;
        const isRemoving = removingUserId === person.user_id;
        return (
          <li
            key={person.user_id}
            className="flex items-center justify-between gap-3 py-2"
          >
            <div className="flex min-w-0 flex-col">
              <Text variant="body" weight="medium" className="truncate">
                {isYou ? `${name} (you)` : name}
              </Text>
              {person.role === "owner" && (
                <Text variant="small" tone="muted">
                  Started this chat
                </Text>
              )}
            </div>
            {isCreator && !isYou && (
              <Button
                variant="ghost"
                size="small"
                tone="quiet-danger"
                loading={isRemoving}
                aria-label={`Remove ${name}`}
                onClick={() => onRemove(person.user_id)}
              >
                Remove
              </Button>
            )}
            {!isCreator && isYou && (
              <Button
                variant="secondary"
                size="small"
                loading={isRemoving}
                onClick={() => onRemove(person.user_id)}
              >
                Leave
              </Button>
            )}
          </li>
        );
      })}
    </ul>
  );
}
