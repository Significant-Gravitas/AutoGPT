import { forwardRef, type ComponentPropsWithoutRef } from "react";

import { getOrgLetters } from "@/components/atoms/OrgTile/helpers";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { UnfoldMoreIcon } from "@hugeicons/core-free-icons";
import { cn } from "@/lib/utils";
import { WaitingDot } from "../../OrganizationSwitcher/components/WaitingDot";
import {
  INVITATION_WAITS,
  type Person,
} from "../../OrganizationSwitcher/helpers";
import { useOrganizationPlaces } from "../../OrganizationSwitcher/useOrganizationPlaces";
import { InitialAvatar } from "./InitialAvatar";

const OPENS = "Open profile menu";

interface Props extends ComponentPropsWithoutRef<"button"> {
  person: Person;
  /** An invitation waits, and nothing else on the page shows it. */
  isInvited: boolean;
}

/** What opens the menu: the person's picture and, for somebody with more than
 *  their own place, which one they are in. A folded sidebar has the pictures
 *  alone. */
export const AccountMenuButton = forwardRef<HTMLButtonElement, Props>(
  function AccountMenuButton({ person, isInvited, className, ...props }, ref) {
    const { isAlone, active, organizations, isInOrganization, isInOwnPlace } =
      useOrganizationPlaces();
    const organization = !isAlone && isInOrganization ? active : null;
    const place = organization
      ? { name: organization.name, line: person.name }
      : !isAlone && isInOwnPlace && person.name
        ? { name: person.name, line: "Personal" }
        : null;

    return (
      <button
        ref={ref}
        type="button"
        aria-label={[
          place
            ? `${OPENS}: ${[place.name, place.line].filter(Boolean).join(", ")}`
            : OPENS,
          isInvited && INVITATION_WAITS,
        ]
          .filter(Boolean)
          .join(". ")}
        data-testid="profile-popout-menu-trigger"
        {...props}
        className={cn(
          "flex min-w-0 cursor-pointer items-center gap-3 text-left outline-none focus-visible:ring-2 focus-visible:ring-border-strong",
          place ? "rounded-lg" : "rounded-full",
          className,
        )}
      >
        <span className="relative inline-flex shrink-0">
          {organization ? (
            <>
              <OrgTile
                name={organization.name}
                letters={getOrgLetters(
                  organization.name,
                  organizations.map(({ name }) => name),
                )}
                avatarUrl={organization.avatarUrl}
                size="medium"
              />
              <span className="absolute -right-1.5 -bottom-1.5 flex rounded-full ring-2 ring-shell">
                <InitialAvatar
                  src={person.avatarSrc}
                  name={person.name}
                  username={person.handle}
                  className="h-[1.125rem] w-[1.125rem]"
                />
              </span>
            </>
          ) : (
            <InitialAvatar
              src={person.avatarSrc}
              name={person.name}
              username={person.handle}
              className="h-8 w-8 shrink-0"
            />
          )}
          {isInvited ? (
            <WaitingDot className="-top-0.5 -right-0.5 ring-shell" />
          ) : null}
        </span>
        {place ? (
          <>
            <span className="flex min-w-0 flex-col group-data-[collapsible=icon]:hidden">
              <Text
                as="span"
                variant="body"
                weight="medium"
                tone="primary"
                className="truncate"
              >
                {place.name}
              </Text>
              {place.line ? (
                <Text
                  as="span"
                  variant="small"
                  tone="secondary"
                  className="truncate"
                >
                  {place.line}
                </Text>
              ) : null}
            </span>
            <Icon
              icon={UnfoldMoreIcon}
              size={14}
              tone="secondary"
              className="shrink-0 group-data-[collapsible=icon]:hidden"
              aria-hidden
            />
          </>
        ) : null}
      </button>
    );
  },
);
