import { Icon } from "@/components/atoms/Icon/Icon";
import { getOrgLetters } from "@/components/atoms/OrgTile/helpers";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import type { Org } from "@/services/org-team/store";
import { Tick02Icon } from "@hugeicons/core-free-icons";
import { StartOrganizationRow } from "../../OrganizationSwitcher/components/StartOrganizationRow";
import { InvitationRows } from "../../OrganizationSwitcher/components/InvitationRows";
import { OrganizationButtons } from "../../OrganizationSwitcher/components/OrganizationButtons";
import { SwitchToList } from "../../OrganizationSwitcher/components/SwitchToList";
import { JUST_YOU, type Person } from "../../OrganizationSwitcher/helpers";
import { useOrganizationFacts } from "../../OrganizationSwitcher/useOrganizationFacts";
import { useOrganizationPlaces } from "../../OrganizationSwitcher/useOrganizationPlaces";
import { InitialAvatar } from "./InitialAvatar";

interface Props {
  person: Person;
  /** Something was picked: the menu closes. */
  onSwitch: () => void;
  /** Opens the dialog that starts an organization. */
  onStart: () => void;
}

/** The top of the menu: where the person is, then where else they can go. */
export function AccountMenuPlaces({ person, onSwitch, onStart }: Props) {
  const { isAlone, active, organizations, isInOwnPlace, isInOrganization } =
    useOrganizationPlaces();

  return (
    <div className="px-2">
      {isAlone ? <InvitationRows onPick={onSwitch} /> : null}
      {active && isInOrganization ? (
        <OrganizationCard
          key={active.id}
          org={active}
          letters={getOrgLetters(
            active.name,
            organizations.map(({ name }) => name),
          )}
        />
      ) : (
        <OwnCard person={person} org={active} isKnown={isInOwnPlace} />
      )}
      {isAlone ? (
        <StartOrganizationRow onStart={onStart} />
      ) : (
        <>
          <div className="mx-1 my-1 h-px bg-surface-active" />
          <SwitchToList person={person} onSwitch={onSwitch} onStart={onStart} />
        </>
      )}
    </div>
  );
}

interface OrganizationCardProps {
  org: Org;
  letters: string;
}

function OrganizationCard({ org, letters }: OrganizationCardProps) {
  const facts = useOrganizationFacts(org);
  return (
    <div
      className="flex flex-col gap-3 px-1 pt-1 pb-2"
      data-testid="account-menu-place"
      data-org-id={org.id}
      aria-current="true"
    >
      <div className="flex items-center gap-3">
        <OrgTile
          name={org.name}
          letters={letters}
          avatarUrl={org.avatarUrl}
          size="large"
        />
        <div className="flex min-w-0 flex-1 flex-col">
          <Text
            as="span"
            variant="large"
            weight="semibold"
            className="line-clamp-2 break-words"
          >
            {org.name}
          </Text>
          {facts.isRoleLoading ? <Skeleton className="my-1 h-3 w-24" /> : null}
          {facts.role ? (
            <Text as="span" variant="small" tone="primary">
              You&apos;re {facts.role}
            </Text>
          ) : null}
          {facts.isPlanLoading ? (
            <Skeleton className="my-1 h-3 w-40" />
          ) : (
            <Text as="span" variant="small" tone="secondary">
              {facts.planLine}
            </Text>
          )}
        </div>
        <OpenMark />
      </div>
      <OrganizationButtons facts={facts} name={org.name} />
    </div>
  );
}

interface OwnCardProps {
  person: Person;
  org: Org | null;
  /** This is where the person is: neither still loading, nor an organization
   *  the list, which failed, can't name, nor a personal one the server hasn't
   *  said is theirs. */
  isKnown: boolean;
}

function OwnCard({ person, org, isKnown }: OwnCardProps) {
  const name = isKnown || !org ? person.name : org.name;
  return (
    <div
      className="flex items-center gap-3 px-1 pt-1 pb-2"
      data-testid="account-menu-place"
      data-org-id={org?.id}
      aria-current={isKnown ? "true" : undefined}
    >
      {isKnown || !org ? (
        <InitialAvatar
          src={person.avatarSrc}
          name={person.name}
          username={person.handle}
        />
      ) : (
        <OrgTile name={org.name} avatarUrl={org.avatarUrl} size="large" />
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        {name ? (
          <Text
            as="span"
            variant="large"
            weight="semibold"
            className="line-clamp-2 break-words"
          >
            {name}
          </Text>
        ) : (
          <Skeleton className="my-1 h-4 w-24" />
        )}
        {isKnown ? (
          <Text as="span" variant="small" tone="secondary">
            {JUST_YOU}
          </Text>
        ) : (
          <Skeleton className="my-1 h-3 w-32" />
        )}
      </div>
      {isKnown ? <OpenMark /> : null}
    </div>
  );
}

function OpenMark() {
  return (
    <Icon
      icon={Tick02Icon}
      size={16}
      tone="success"
      className="shrink-0"
      aria-hidden="true"
    />
  );
}
