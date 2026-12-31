import { Button } from "@/components/atoms/Button/Button";
import { getOrgLetters } from "@/components/atoms/OrgTile/helpers";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { rowLine } from "@/components/layout/Navbar/components/OrganizationSwitcher/helpers";
import { useSwitchPlace } from "@/components/layout/Navbar/components/OrganizationSwitcher/useSwitchPlace";
import { buttonWithName } from "@/services/org-team/invitation-words";
import type { Org } from "@/services/org-team/store";

import { PlaceOnCard } from "./PlaceOnCard";

interface Props {
  org: Org;
  organizations: Org[];
  /** Nothing else on the card comes before it. */
  isFirstStep: boolean;
}

export function OrganizationRow({ org, organizations, isFirstStep }: Props) {
  const { switchToOrganization } = useSwitchPlace();
  const isOnly = organizations.length === 1;

  return (
    <PlaceOnCard
      picture={
        <OrgTile
          name={org.name}
          letters={getOrgLetters(
            org.name,
            organizations.map(({ name }) => name),
          )}
          avatarUrl={org.avatarUrl}
          size="large"
        />
      }
      name={org.name}
      line={rowLine(org, organizations)}
    >
      <Button
        variant={isOnly && isFirstStep ? "primary" : "secondary"}
        size="small"
        className="max-md:w-full"
        aria-label={`Switch to ${org.name}`}
        onClick={() => void switchToOrganization(org)}
      >
        {isOnly ? buttonWithName("Switch to", org.name, "Switch") : "Switch"}
      </Button>
    </PlaceOnCard>
  );
}
