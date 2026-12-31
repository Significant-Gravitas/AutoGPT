import { Building03Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { PLAN_READY } from "@/components/contextual/StartOrganization/useStartOffer";

import { PlaceOnCard } from "./PlaceOnCard";

interface Props {
  /** Nothing else on the card comes before it. */
  isFirstStep: boolean;
  onStart: () => void;
}

/** The team plan that waits for the person, which starts with their
 *  organization. */
export function PlanRow({ isFirstStep, onStart }: Props) {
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
        onClick={onStart}
      >
        Create organization
      </Button>
    </PlaceOnCard>
  );
}
