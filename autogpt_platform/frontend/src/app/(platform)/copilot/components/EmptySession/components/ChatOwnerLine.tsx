import { ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { ChatPlace } from "../chatPlace";
import { SlottedText } from "./SlottedText";
import { PlaceTile } from "./PlaceTile";

interface Props {
  id: string;
  /** Where the chat goes. Null while that isn't known: the line then says
   *  only what holds everywhere. */
  place: ChatPlace | null;
}

const PRIVACY = "Only you see this chat.";

/** Under a new chat's composer: who gets its workflows and who sees it. */
export function ChatOwnerLine({ id, place }: Props) {
  return (
    <div className="flex items-start gap-2 px-2 pt-3">
      {place ? (
        <PlaceTile place={place} />
      ) : (
        <Icon
          icon={ViewOffSlashIcon}
          size={16}
          tone="secondary"
          className="mt-0.5 shrink-0"
        />
      )}
      <Text
        id={id}
        variant="small"
        tone={place ? "secondary" : "primary"}
        weight={place ? undefined : "medium"}
        className="min-w-0 break-words"
      >
        {place && (
          <>
            <Text as="span" variant="small" weight="medium" tone="primary">
              <SlottedText
                template="Workflows go to {place}."
                slots={{ place: <bdi>{place.name}</bdi> }}
              />
            </Text>{" "}
          </>
        )}
        {PRIVACY}
      </Text>
    </div>
  );
}
