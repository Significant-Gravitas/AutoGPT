import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { environment } from "@/services/environment";
import * as React from "react";
import { useIsPlaceChipShown } from "@/app/(platform)/PlatformChrome/components/PlaceChip/useHasPlaceChip";
import { StartOrganizationDialog } from "@/components/contextual/StartOrganization/StartOrganizationDialog";
import { cn } from "@/lib/utils";
import { useWaitingNews } from "../OrganizationSwitcher/useWaitingNews";
import { MenuItemGroup } from "../../helpers";
import { useOptionalSidebar } from "@/components/molecules/Sidebar/Sidebar";
import { useOrganizationPlaces } from "../OrganizationSwitcher/useOrganizationPlaces";
import { AccountLogoutOption } from "./components/AccountLogoutOption";
import { AccountMenuActivityRow } from "./components/AccountMenuActivityRow";
import { AccountMenuAloneRows } from "./components/AccountMenuAloneRows";
import { AccountMenuButton } from "./components/AccountMenuButton";
import { AccountMenuFeedbackRow } from "./components/AccountMenuFeedbackRow";
import { AccountMenuHeader } from "./components/AccountMenuHeader";
import { AccountMenuPlaces } from "./components/AccountMenuPlaces";
import { AccountMenuRow } from "./components/AccountMenuRow";
import { AccountMenuTourRow } from "./components/AccountMenuTourRow";
import { AccountMenuYourLine } from "./components/AccountMenuYourLine";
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
  const [isStarting, setIsStarting] = React.useState(false);
  const isPhone = useOptionalSidebar()?.isMobile ?? false;
  const { isOn, isAlone, listState } = useOrganizationPlaces();
  const news = useWaitingNews();
  const isChipShown = useIsPlaceChipShown();
  // On a phone the chip on the page holds them, while it is there.
  const showsPlaces =
    isOn && (!isPhone || (!isChipShown && !isAlone && listState !== "loading"));
  // With no other place there is no chip.
  const isAloneOnPhone = isOn && isPhone && isAlone;
  // The dot says what the menu holds: a phone's chip has both, where there is
  // one, and while the places load neither does.
  const holdsNews = showsPlaces || isAloneOnPhone;
  const person = {
    name: isLoading ? undefined : userName,
    handle: userHandle,
    avatarSrc,
  };

  // The dialog is part of the menu, and goes with it.
  function handleOpenChange(open: boolean) {
    setIsOpen(open);
    if (!open) setIsStarting(false);
  }

  return (
    <Popover open={isOpen} onOpenChange={handleOpenChange}>
      <PopoverTrigger asChild>
        <AccountMenuButton
          person={{ name: userName, handle: userHandle, avatarSrc }}
          news={holdsNews ? news : null}
          aria-controls={popupId}
          aria-haspopup="true"
        />
      </PopoverTrigger>

      <PopoverContent
        id={popupId}
        side={side}
        align={align}
        sideOffset={8}
        collisionPadding={{ top: 16 }}
        variant="menu"
        className={cn(
          "max-h-[var(--radix-popover-content-available-height)] overflow-y-auto",
          showsPlaces ? "w-80" : "w-72",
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
              onSwitch={() => handleOpenChange(false)}
              onStart={() => setIsStarting(true)}
            />
          )}
          {isAloneOnPhone ? (
            <AccountMenuAloneRows
              onPick={() => handleOpenChange(false)}
              onStart={() => setIsStarting(true)}
            />
          ) : null}
          {isOn ? (
            <StartOrganizationDialog
              open={isStarting}
              onOpenChange={setIsStarting}
            />
          ) : null}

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
