import { ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { PlaceTile } from "@/components/contextual/TeamPicker/PlaceTile";
import type { WorkPlace } from "@/components/contextual/TeamPicker/workPlace";
import { SlottedText } from "@/components/atoms/SlottedText/SlottedText";

interface Props {
  id: string;
  /** Where the chat goes. Null while that isn't known: the line then says
   *  only what holds everywhere. */
  place: WorkPlace | null;
  /** The expert who can't add workflows there, for the person who talks to it
   *  may not. */
  refusedExpert: string | null;
}

const PRIVACY = "Only you see this chat.";

/** Under a new chat's composer: who gets its workflows and who sees it. */
export function ChatOwnerLine({ id, place, refusedExpert }: Props) {
  if (place && refusedExpert !== null) {
    return (
      <div className="flex items-start gap-2 px-2 pt-3">
        <PlaceTile place={place} />
        <Text
          id={id}
          variant="small"
          tone="secondary"
          className="min-w-0 break-words"
        >
          <SlottedText
            template="Only {place}'s owner and admins can add company-wide workflows, so {expert} can't save one here. Ask Otto in one of your teams."
            slots={{
              place: <bdi>{place.name}</bdi>,
              expert: <bdi>{refusedExpert}</bdi>,
            }}
          />
        </Text>
      </div>
    );
  }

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
