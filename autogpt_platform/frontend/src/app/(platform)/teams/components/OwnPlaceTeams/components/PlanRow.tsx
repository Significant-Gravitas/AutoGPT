import { Building03Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { StartOrganizationDialog } from "@/components/contextual/StartOrganization/StartOrganizationDialog";
import { PLAN_READY } from "@/components/contextual/StartOrganization/useStartOffer";

import { PlaceOnCard } from "./PlaceOnCard";

interface Props {
  /** Nothing else on the card comes before it. */
  isFirstStep: boolean;
}

/** The team plan that waits for the person, which starts with their
 *  organization. */
export function PlanRow({ isFirstStep }: Props) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <PlaceOnCard
      picture={
        <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-surface-active">
          <Icon icon={Building03Icon} size={20} tone="body" />
        </span>
      }
      name={PLAN_READY}
    >
      <Button
        variant={isFirstStep ? "primary" : "secondary"}
        size="small"
        className="max-md:w-full"
        onClick={() => setIsOpen(true)}
      >
        Create organization
      </Button>
      <StartOrganizationDialog open={isOpen} onOpenChange={setIsOpen} />
    </PlaceOnCard>
  );
}
