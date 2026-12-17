import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { useId } from "react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskStarterView } from "../../types";
import { TaskRow, TaskRowList } from "../TaskRows/TaskRows";

interface Props {
  starters: HomeTaskStarterView[];
  onPick: (starter: HomeTaskStarterView) => void;
}

/** The other starters, one row each in a card the width of Home; picking
 *  one puts it in the starter card. */
export function StarterList({ starters, onPick }: Props) {
  const listId = useId();
  if (!starters.length) return null;
  return (
    <div className="mt-6">
      <Text
        as="h3"
        variant="body-sm"
        weight="medium"
        tone="secondary"
        className="mx-1 mb-2"
      >
        Or start with
      </Text>
      <TaskRowList>
        {starters.map((starter, index) => (
          <TaskRow
            key={starter.id}
            expert={starter.expert}
            title={starter.title}
            line={`${starter.expert.name}, ${starter.expert.role}`}
            titleId={`${listId}-${index}`}
            end={
              <Icon
                icon={ArrowRight01Icon}
                size={16}
                tone="subtle"
                aria-hidden
              />
            }
            onOpen={() => onPick(starter)}
          />
        ))}
      </TaskRowList>
    </div>
  );
}
