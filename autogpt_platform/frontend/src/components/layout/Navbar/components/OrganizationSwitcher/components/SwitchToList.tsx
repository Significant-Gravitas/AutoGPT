import { Button } from "@/components/atoms/Button/Button";
import { getOrgLetters } from "@/components/atoms/OrgTile/helpers";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";
import { useId } from "react";
import { InitialAvatar } from "../../AccountMenu/components/InitialAvatar";
import { JUST_YOU, type Person, rowLine } from "../helpers";
import { useAskForOwnPlace } from "../useAskForOwnPlace";
import { useOrganizationPlaces } from "../useOrganizationPlaces";
import { useSwitchPlace } from "../useSwitchPlace";
import { StartOrganizationRow } from "./StartOrganizationRow";
import { InvitationRows } from "./InvitationRows";
import { PlaceRow } from "./PlaceRow";

interface Props {
  person: Person;
  /** A place was picked: what holds the list closes. */
  onSwitch: () => void;
  /** Opens the dialog that starts an organization. */
  onStart: () => void;
}

/** Every place to switch to: those the person is invited to, the other
 *  organizations, then their own. */
export function SwitchToList({ person, onSwitch, onStart }: Props) {
  const labelID = useId();
  const { switchToOrganization, switchToOwnPlace } = useSwitchPlace();
  const { organizations, ownPlace, active, listState } =
    useOrganizationPlaces();
  useAskForOwnPlace();
  const names = organizations.map(({ name }) => name);

  function handleSwitch(switchPlace: (org: Org) => Promise<void>, org: Org) {
    onSwitch();
    void switchPlace(org);
  }

  return (
    <div role="group" aria-labelledby={labelID} data-testid="switch-to">
      <Text
        id={labelID}
        as="span"
        variant="small"
        weight="medium"
        tone="subtle"
        className="mx-2 mt-3 mb-1 block"
      >
        Switch to
      </Text>
      <InvitationRows onPick={onSwitch} />
      {listState === "loading" ? <LoadingRows /> : null}
      {listState === "failed" ? <CouldNotLoad /> : null}
      <div className="flex flex-col gap-0.5">
        {listState === "ready" ? (
          <>
            {organizations
              .filter((org) => org.id !== active?.id)
              .map((org) => (
                <PlaceRow
                  key={org.id}
                  data-org-id={org.id}
                  picture={
                    <OrgTile
                      name={org.name}
                      letters={getOrgLetters(org.name, names)}
                      avatarUrl={org.avatarUrl}
                      size="medium"
                    />
                  }
                  name={org.name}
                  line={rowLine(org, organizations)}
                  onClick={() => handleSwitch(switchToOrganization, org)}
                />
              ))}
            {ownPlace && ownPlace.id !== active?.id ? (
              <PlaceRow
                data-org-id={ownPlace.id}
                picture={
                  <InitialAvatar
                    src={person.avatarSrc}
                    name={person.name}
                    username={person.handle}
                    className="h-8 w-8"
                  />
                }
                name={person.name ?? ownPlace.name}
                line={JUST_YOU}
                onClick={() => handleSwitch(switchToOwnPlace, ownPlace)}
              />
            ) : null}
          </>
        ) : null}
        <StartOrganizationRow onStart={onStart} />
      </div>
    </div>
  );
}

function LoadingRows() {
  return (
    <div
      role="status"
      aria-label="Loading your organizations"
      className="flex flex-col gap-0.5"
    >
      {[1, 2, 3].map((row) => (
        <div
          key={row}
          className="flex items-center gap-3 px-2 py-2 max-md:min-h-14"
        >
          <Skeleton className="size-8 shrink-0 rounded-lg" />
          <div className="flex flex-1 flex-col gap-2">
            <Skeleton className="h-3.5 w-28" />
            <Skeleton className="h-3 w-20" />
          </div>
        </div>
      ))}
    </div>
  );
}

function CouldNotLoad() {
  const retryLookup = useOrgTeamStore((state) => state.retryLookup);
  return (
    <div className="flex flex-col items-start gap-3 px-2 pt-1 pb-2">
      <Text variant="body" tone="secondary">
        Couldn&apos;t load your organizations.
      </Text>
      <Button variant="secondary" size="small" onClick={retryLookup}>
        Try again
      </Button>
    </div>
  );
}
