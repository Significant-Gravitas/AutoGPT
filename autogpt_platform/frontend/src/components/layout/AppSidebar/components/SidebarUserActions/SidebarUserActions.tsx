"use client";

import { tourTarget } from "@/lib/tour-targets";
import { useIsBillingEnabled } from "@/hooks/useIsBillingEnabled";
import { AccountMenu } from "@/components/layout/Navbar/components/AccountMenu/AccountMenu";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { useOwnProfile } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOwnProfile";
import { Wallet } from "@/components/layout/Navbar/components/Wallet/Wallet";
import { getAccountMenuItems } from "@/components/layout/Navbar/helpers";
import {
  SidebarFooter,
  useSidebar,
} from "@/components/molecules/Sidebar/Sidebar";
import {
  Tooltip as SidebarTooltip,
  TooltipContent as SidebarTooltipContent,
  TooltipTrigger as SidebarTooltipTrigger,
  TooltipPortal,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { useAuth } from "@/lib/auth/hooks/useAuth";

export function SidebarUserActions() {
  const { user, isLoggedIn, isUserLoading } = useAuth();
  const { state, isMobile } = useSidebar();
  // A phone's drawer is always whole, whatever a computer's was left at.
  const isCollapsed = state === "collapsed" && !isMobile;
  const isBillingEnabled = useIsBillingEnabled();
  const { isInOrganization } = useOrganizationPlaces();
  const dynamicMenuItems = getAccountMenuItems(
    user?.role,
    isBillingEnabled,
    isInOrganization,
  );

  const { data: profile, isLoading: isProfileLoading } = useOwnProfile();

  if (!isLoggedIn) return null;

  const isLoadingProfile = isProfileLoading || isUserLoading;

  const accountMenu = (
    <AccountMenu
      userName={profile?.name || profile?.username}
      userHandle={profile?.username}
      userEmail={user?.email}
      avatarSrc={profile?.avatar_url ?? ""}
      menuItemGroups={dynamicMenuItems}
      isLoading={isLoadingProfile}
      side="top"
      align="start"
    />
  );

  return (
    <SidebarFooter
      {...tourTarget("account")}
      surface="muted"
      divided
      className="sticky bottom-0 z-raised mt-auto shrink-0 px-4"
    >
      <div className="flex w-full items-center justify-between gap-2 group-data-[collapsible=icon]:-ml-2 group-data-[collapsible=icon]:flex-col group-data-[collapsible=icon]:items-start group-data-[collapsible=icon]:gap-1">
        {isCollapsed ? (
          <SidebarTooltip inheritDelay>
            <SidebarTooltipTrigger asChild>
              <div>{accountMenu}</div>
            </SidebarTooltipTrigger>
            <TooltipPortal>
              <SidebarTooltipContent side="right">
                Account
              </SidebarTooltipContent>
            </TooltipPortal>
          </SidebarTooltip>
        ) : (
          accountMenu
        )}
        {/* Shown in the collapsed rail too: a new account starts there, and
            a wallet that only appears once the sidebar is expanded is one
            new users never find. */}
        {profile && (
          <div {...tourTarget("wallet")} className="shrink-0">
            <Wallet key={profile.username} compact />
          </div>
        )}
      </div>
    </SidebarFooter>
  );
}
