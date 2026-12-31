import { Icon } from "@/components/atoms/Icon/Icon";
import { useStartOffer } from "@/components/contextual/StartOrganization/useStartOffer";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { useOrganizationPlaces } from "../useOrganizationPlaces";
import { PlaceRow } from "./PlaceRow";

interface Props {
  /** Opens the dialog. Whoever lists the row holds it, as the row can go while
   *  somebody types. */
  onStart: () => void;
}

/** The way to an organization of one's own. */
export function StartOrganizationRow({ onStart }: Props) {
  const { hasStartRow } = useOrganizationPlaces();
  const offer = useStartOffer();
  if (!offer || !hasStartRow) return null;

  return (
    <PlaceRow
      picture={
        <span className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-dashed border-border-strong">
          <Icon icon={PlusSignIcon} size={16} tone="body" />
        </span>
      }
      name={offer.name}
      line={offer.line}
      wrapsLine
      onClick={onStart}
      data-testid="start-organization-row"
    />
  );
}
