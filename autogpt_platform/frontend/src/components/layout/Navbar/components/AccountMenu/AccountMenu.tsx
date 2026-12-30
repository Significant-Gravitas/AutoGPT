import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { environment } from "@/services/environment";
import * as React from "react";
import { useIsPlaceChipShown } from "@/app/(platform)/PlatformChrome/components/PlaceChip/useHasPlaceChip";
import { cn } from "@/lib/utils";
import { MenuItemGroup } from "../../helpers";
import { useOptionalSidebar } from "@/components/molecules/Sidebar/Sidebar";
import { useOrganizationPlaces } from "../OrganizationSwitcher/useOrganizationPlaces";
import { AccountLogoutOption } from "./components/AccountLogoutOption";
import { AccountMenuActivityRow } from "./components/AccountMenuActivityRow";
import { AccountMenuCreateRow } from "./components/AccountMenuCreateRow";
import { AccountMenuFeedbackRow } from "./components/AccountMenuFeedbackRow";
import { AccountMenuHeader } from "./components/AccountMenuHeader";
import { AccountMenuPlaces } from "./components/AccountMenuPlaces";
import { AccountMenuRow } from "./components/AccountMenuRow";
import { AccountMenuTourRow } from "./components/AccountMenuTourRow";
import { AccountMenuYourLine } from "./components/AccountMenuYourLine";
import { InitialAvatar } from "./components/InitialAvatar";
import { getAccountMenuIcon } from "./helpers";

interface Props {
  userName?: string;
  userHandle?: string;
  userEmail?: string;
  avatarSrc?: string;
  menuItemGroups: MenuItemGroup[];
  isLoading?: boolean;
  side?: "top" | "right" | "bottom" | "left";
  align?: "start" | "center" | "end";
}

export function AccountMenu({
  userName,
  userHandle,
  userEmail,
  avatarSrc,
  menuItemGroups,
  isLoading = false,
  side = "top",
  align = "start",
}: Props) {
  const popupId = React.useId();
  const [isOpen, setIsOpen] = React.useState(false);
  const isPhone = useOptionalSidebar()?.isMobile ?? false;
  const { isOn, isAlone, listState } = useOrganizationPlaces();
  const isChipShown = useIsPlaceChipShown();
  // On a phone the chip on the page holds them, while it is there.
  const showsPlaces =
    isOn && (!isPhone || (!isChipShown && !isAlone && listState !== "loading"));
  // With no other place there is no chip.
  const isAloneOnPhone = isOn && isPhone && isAlone;
  const person = {
    name: isLoading ? undefined : userName,
    handle: userHandle,
    avatarSrc,
  };

  return (
    <Popover open={isOpen} onOpenChange={setIsOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          className="flex cursor-pointer items-center space-x-3 rounded-full outline-none focus-visible:ring-2 focus-visible:ring-border-strong"
          aria-label="Open profile menu"
          aria-controls={popupId}
          aria-haspopup="true"
          data-testid="profile-popout-menu-trigger"
        >
          <InitialAvatar
            src={avatarSrc}
            name={userName}
            username={userHandle}
            className="h-8 w-8"
          />
        </button>
      </PopoverTrigger>

      <PopoverContent
        id={popupId}
        side={side}
        align={align}
        sideOffset={8}
        collisionPadding={{ top: 16 }}
        variant="menu"
        className={cn(
          !showsPlaces
            ? "w-72 overflow-hidden"
            : "max-h-[var(--radix-popover-content-available-height)] w-80 overflow-y-auto",
        )}
        data-testid="account-menu-popover"
      >
        <div className="py-2">
          {!showsPlaces ? (
            <div className="px-2">
              <AccountMenuHeader
                isInOwnPlace={isAloneOnPhone}
                userName={userName}
                userHandle={userHandle}
                userEmail={userEmail}
                avatarSrc={avatarSrc}
                isLoading={isLoading}
              />
            </div>
          ) : (
            <AccountMenuPlaces
              person={person}
              onSwitch={() => setIsOpen(false)}
            />
          )}
          {isAloneOnPhone ? <AccountMenuCreateRow /> : null}

          {menuItemGroups.map((group, groupIndex) => {
            const isLogoutGroup = group.items.some(
              (item) => item.text === "Log out",
            );
            const showDivider = groupIndex === 0 || isLogoutGroup;

            return (
              <React.Fragment key={`group-${groupIndex}`}>
                {showDivider && (
                  <div className="mx-3 my-1 h-px bg-surface-active" />
                )}
                {groupIndex === 0 && showsPlaces && (
                  <AccountMenuYourLine person={person} email={userEmail} />
                )}
                <div className="px-2 py-1">
                  <ul className="flex flex-col gap-0.5">
                    {/* Help lives in the last group: replaying the first-run
                        walkthrough sits with "What's new" and the docs. */}
                    {isLogoutGroup && (
                      <li>
                        <AccountMenuTourRow />
                      </li>
                    )}
                    {group.items.map((item, itemIndex) => {
                      const key = `${groupIndex}-${itemIndex}-${item.text}`;
                      const icon = getAccountMenuIcon(item.icon);

                      if (item.text === "Log out") {
                        return (
                          <li key={key}>
                            <AccountLogoutOption />
                          </li>
                        );
                      }

                      if (item.href) {
                        return (
                          <li key={key}>
                            <AccountMenuRow
                              as="link"
                              href={item.href}
                              external={item.external}
                              icon={icon}
                              label={item.text}
                            />
                          </li>
                        );
                      }

                      return (
                        <li key={key}>
                          <AccountMenuRow
                            as="button"
                            onClick={item.onClick}
                            icon={icon}
                            label={item.text}
                          />
                        </li>
                      );
                    })}
                    {groupIndex === 0 && (
                      <>
                        <li>
                          <AccountMenuActivityRow />
                        </li>
                        {environment.isCloud() && (
                          <li>
                            <AccountMenuFeedbackRow />
                          </li>
                        )}
                      </>
                    )}
                  </ul>
                </div>
              </React.Fragment>
            );
          })}
        </div>
      </PopoverContent>
    </Popover>
  );
}
