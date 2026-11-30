import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { environment } from "@/services/environment";
import * as React from "react";
import { MenuItemGroup } from "../../helpers";
import { AccountLogoutOption } from "./components/AccountLogoutOption";
import { AccountMenuActivityRow } from "./components/AccountMenuActivityRow";
import { AccountMenuFeedbackRow } from "./components/AccountMenuFeedbackRow";
import { AccountMenuHeader } from "./components/AccountMenuHeader";
import { AccountMenuRow } from "./components/AccountMenuRow";
import { AccountMenuTourRow } from "./components/AccountMenuTourRow";
import {
  AccountMenuCreateOrgProvider,
  CreateOrganizationDialog,
} from "./components/CreateOrganizationDialog";
import { InitialAvatar } from "./components/InitialAvatar";
import { getAccountMenuIcon } from "./helpers";

function isInsideOrgSubmenu(event: Event): boolean {
  return (
    event.target instanceof Element &&
    event.target.closest('[data-testid="account-menu-org-popover"]') !== null
  );
}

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
  const [isMenuOpen, setIsMenuOpen] = React.useState(false);
  const [isCreateOrgOpen, setIsCreateOrgOpen] = React.useState(false);
  const openingDialogRef = React.useRef(false);
  const profileTriggerRef = React.useRef<HTMLButtonElement>(null);

  function handleOpenCreateOrg() {
    openingDialogRef.current = true;
    setIsMenuOpen(false);
    setIsCreateOrgOpen(true);
  }

  return (
    <Popover open={isMenuOpen} onOpenChange={setIsMenuOpen}>
      <PopoverTrigger asChild>
        <button
          ref={profileTriggerRef}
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
        variant="menu"
        className="w-72 overflow-hidden"
        data-testid="account-menu-popover"
        onCloseAutoFocus={(event) => {
          if (openingDialogRef.current) {
            openingDialogRef.current = false;
            event.preventDefault();
          }
        }}
        onInteractOutside={(event) => {
          if (isInsideOrgSubmenu(event)) {
            event.preventDefault();
          }
        }}
      >
        <div className="py-2">
          <div className="px-2">
            <AccountMenuCreateOrgProvider value={handleOpenCreateOrg}>
              <AccountMenuHeader
                userName={userName}
                userHandle={userHandle}
                userEmail={userEmail}
                avatarSrc={avatarSrc}
                isLoading={isLoading}
              />
            </AccountMenuCreateOrgProvider>
          </div>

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
      <CreateOrganizationDialog
        open={isCreateOrgOpen}
        onOpenChange={setIsCreateOrgOpen}
        getFallbackOpener={() => profileTriggerRef.current}
      />
    </Popover>
  );
}
