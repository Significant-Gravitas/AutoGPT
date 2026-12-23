import { ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { getTeamLineTemplate } from "../helpers";
import { SlottedText } from "./SlottedText";
import type { ChatPlaces } from "./TeamChip/helpers";

interface Props {
  id: string;
  /** Where the chat starts, when the greeting names it. */
  places: ChatPlaces | null;
}

/** Under a new chat's composer: who sees the chat and who gets its workflows. */
export function ChatOwnerLine({ id, places }: Props) {
  return (
    <div className="flex items-start gap-2 px-2 pt-3">
      <Icon
        icon={ViewOffSlashIcon}
        size={16}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <Text
        id={id}
        variant="small"
        tone="secondary"
        className="min-w-0 break-words"
      >
        <Text as="span" variant="small" weight="medium" tone="primary">
          Only you see this chat.
        </Text>
        {places && (
          <>
            {" "}
            <SlottedText
              template={getTeamLineTemplate(places.selected)}
              slots={{
                place: <bdi>{places.selected.name}</bdi>,
                organization: <bdi>{places.organization.name}</bdi>,
              }}
            />
          </>
        )}
      </Text>
    </div>
  );
}
