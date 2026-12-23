import { LockIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { ChatPlace } from "../../../chatPlace";
import { getPlaceDetail } from "../helpers";
import { PlaceTile } from "./PlaceTile";

interface Props {
  place: ChatPlace;
  organizationName: string;
  isSelected: boolean;
  isTabStop: boolean;
  /** A drawer's rows show an empty circle where the others have nothing. */
  isDrawer: boolean;
  onSelect: (teamID: string | null) => void;
}

export function PlaceRow({
  place,
  organizationName,
  isSelected,
  isTabStop,
  isDrawer,
  onSelect,
}: Props) {
  const detail = getPlaceDetail(place, organizationName);
  return (
    <button
      type="button"
      role="radio"
      aria-checked={isSelected}
      tabIndex={isTabStop ? 0 : -1}
      data-place-option
      onClick={() => onSelect(place.teamID)}
      className={cn(
        "flex w-full items-center gap-3 rounded-lg px-2 text-left transition-colors outline-none hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:ring-1 focus-visible:ring-focus focus-visible:ring-inset",
        isDrawer ? "min-h-12 py-2" : "min-h-10 py-1.5",
        isSelected && "bg-surface-hover",
      )}
    >
      <PlaceTile place={place} />
      <span className="flex min-w-0 flex-1 flex-col">
        <Text
          as="span"
          variant="body"
          weight="medium"
          tone="primary"
          className="truncate"
        >
          <bdi>{place.name}</bdi>
        </Text>
        {detail && (
          <Text
            as="span"
            variant="small"
            tone="secondary"
            className="flex min-w-0 items-start gap-1"
          >
            {place.kind === "private" && (
              <Icon icon={LockIcon} size={12} className="mt-0.5 shrink-0" />
            )}
            <span className="min-w-0 break-words">{detail}</span>
          </Text>
        )}
      </span>
      <SelectedMark isSelected={isSelected} isDrawer={isDrawer} />
    </button>
  );
}

function SelectedMark({
  isSelected,
  isDrawer,
}: Pick<Props, "isSelected" | "isDrawer">) {
  if (!isDrawer) {
    return isSelected ? (
      <Icon icon={Tick02Icon} size={16} className="shrink-0" />
    ) : null;
  }
  return (
    <span
      aria-hidden
      className={cn(
        "flex size-5 shrink-0 items-center justify-center rounded-full border",
        isSelected
          ? "border-action bg-action text-action-foreground"
          : "border-border-strong",
      )}
    >
      {isSelected && <Icon icon={Tick02Icon} size={12} />}
    </span>
  );
}
