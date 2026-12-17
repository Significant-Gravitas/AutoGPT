import { Text } from "@/components/atoms/Text/Text";
import { DropdownMenuItem } from "@/components/molecules/DropdownMenu/DropdownMenu";
import { ExpertAvatar } from "../../../ChatMessagesContainer/components/ExpertAvatar/ExpertAvatar";
import type { ExpertTaskPerson } from "../../helpers";

interface Props {
  teammates: ExpertTaskPerson[];
  onReassign: (expertId: string) => void;
}

/** One menu item per Expert the task can go to: face, name and role. */
export function TeammateItems({ teammates, onReassign }: Props) {
  return teammates.map((person) => (
    <DropdownMenuItem
      key={person.id}
      onSelect={() => onReassign(person.id)}
      aria-label={`Give it to ${person.name}, ${person.role}`}
    >
      <span className="flex min-w-0 items-center gap-2.5 py-0.5">
        <ExpertAvatar
          name={person.name}
          avatarUrl={person.avatarUrl}
          color={person.color}
          size="sm"
        />
        <span className="flex min-w-0 flex-col">
          <Text as="span" variant="body" tone="primary" className="break-words">
            {person.name}
          </Text>
          <Text
            as="span"
            variant="small"
            tone="secondary"
            className="break-words"
          >
            {person.role}
          </Text>
        </span>
      </span>
    </DropdownMenuItem>
  ));
}
