import { Icon } from "@/components/atoms/Icon/Icon";
import { StartOrganizationDialog } from "@/components/contextual/StartOrganization/StartOrganizationDialog";
import { useStartOffer } from "@/components/contextual/StartOrganization/useStartOffer";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { PlaceRow } from "./PlaceRow";

/** The way to an organization of one's own. */
export function StartOrganizationRow() {
  const [isOpen, setIsOpen] = useState(false);
  const offer = useStartOffer();

  return (
    <>
      {offer ? (
        <PlaceRow
          picture={
            <span className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-dashed border-border-strong">
              <Icon icon={PlusSignIcon} size={16} tone="body" />
            </span>
          }
          name={offer.name}
          line={offer.line}
          onClick={() => setIsOpen(true)}
          data-testid="start-organization-row"
        />
      ) : null}
      <StartOrganizationDialog open={isOpen} onOpenChange={setIsOpen} />
    </>
  );
}
