"use client";

import { getOrgLetters } from "@/components/atoms/OrgTile/helpers";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { InitialAvatar } from "@/components/layout/Navbar/components/AccountMenu/components/InitialAvatar";
import { WaitingDot } from "@/components/layout/Navbar/components/OrganizationSwitcher/components/WaitingDot";
import { INVITATION_WAITS } from "@/components/layout/Navbar/components/OrganizationSwitcher/helpers";
import { useAskForOwnPlace } from "@/components/layout/Navbar/components/OrganizationSwitcher/useAskForOwnPlace";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { useOwnProfile } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOwnProfile";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { useIsChatSession } from "../../useIsChatSession";
import { PlaceSheet } from "./components/PlaceSheet";
import { getPageName } from "./helpers";
import { useIsHomeScrolled } from "./useIsHomeScrolled";

/** On a phone, where the person is, beside the page's name. It opens the way
 *  to their other places. */
export function PlaceChip() {
  const pathname = usePathname();
  const isChatSession = useIsChatSession();
  const { isAlone, active } = useOrganizationPlaces();
  useAskForOwnPlace();
  if (isAlone || !active || isChatSession) return null;
  // Another page or place starts at its top.
  return <Chip key={`${pathname}:${active.id}`} pathname={pathname} />;
}

function Chip({ pathname }: { pathname: string }) {
  const [isOpen, setIsOpen] = useState(false);
  const isHomeScrolled = useIsHomeScrolled();
  const { active, organizations, isInOrganization, isInOwnPlace } =
    useOrganizationPlaces();
  const { data: profile } = useOwnProfile();
  const isInvited = useWaitingInvitations().invitations.length > 0;
  const pageName = getPageName(pathname, useExpertsLabels().name, isInOwnPlace);
  if (!active) return null;
  // Its own name while the server hasn't said it is the person's.
  const placeName = isInOwnPlace ? "Personal" : active.name;

  const person = {
    name: profile?.name || profile?.username,
    handle: profile?.username,
    avatarSrc: profile?.avatar_url ?? "",
  };

  return (
    <div className="flex min-w-0 items-center gap-2 md:hidden">
      {pageName ? (
        <Text
          as="span"
          variant="large"
          weight="medium"
          className="shrink-0 whitespace-nowrap"
        >
          {pageName} in
        </Text>
      ) : null}
      {isHomeScrolled ? null : (
        <button
          type="button"
          aria-haspopup="dialog"
          aria-expanded={isOpen}
          data-testid="place-chip"
          onClick={() => setIsOpen(true)}
          className="pointer-events-auto relative inline-flex h-9 max-w-[min(15rem,calc(100vw-9rem))] min-w-0 items-center gap-1.5 rounded-pill border border-border-base bg-surface pr-2.5 pl-1.5 shadow-md transition-colors outline-none hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-focus"
        >
          {isInOwnPlace ? (
            <InitialAvatar
              src={person.avatarSrc}
              name={person.name}
              username={person.handle}
              className="h-6 w-6"
            />
          ) : (
            <OrgTile
              name={active.name}
              letters={getOrgLetters(
                active.name,
                organizations.map(({ name }) => name),
              )}
              avatarUrl={active.avatarUrl}
            />
          )}
          <Text
            as="span"
            variant="body"
            weight="medium"
            tone="body"
            className="truncate"
          >
            {placeName}
          </Text>
          <Icon
            icon={ArrowDown01Icon}
            size={14}
            tone="secondary"
            className="shrink-0"
            aria-hidden
          />
          {isInvited ? (
            <>
              <span className="sr-only">{INVITATION_WAITS}</span>
              <WaitingDot className="-top-0.5 -right-0.5 ring-canvas" />
            </>
          ) : null}
        </button>
      )}
      <PlaceSheet
        title={placeName}
        organization={isInOrganization ? active : null}
        isOwnPlace={isInOwnPlace}
        person={person}
        isOpen={isOpen}
        onOpenChange={setIsOpen}
      />
    </div>
  );
}
