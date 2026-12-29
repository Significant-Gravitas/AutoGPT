"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import * as React from "react";
import { AccountMenuOrgList } from "./AccountMenuOrgList";
import { InitialAvatar } from "./InitialAvatar";
import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

interface Props {
  /** The person's name opens the list of organizations. */
  hasOrgList: boolean;
  userName?: string;
  userHandle?: string;
  userEmail?: string;
  avatarSrc?: string;
  isLoading?: boolean;
}

export function AccountMenuHeader({
  hasOrgList,
  userName,
  userHandle,
  userEmail,
  avatarSrc,
  isLoading = false,
}: Props) {
  const popupId = React.useId();
  const [isOpen, setIsOpen] = React.useState(false);
  // A phone has no room beside the menu, and a popover keeps to its side even
  // when that is off the screen, so there it opens over the menu instead.
  const isPhone = useBreakpoint() === "base";
  const collaborationEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const profile = (
    <>
      <InitialAvatar
        src={avatarSrc}
        name={userName}
        username={userHandle}
        className="h-8 w-8"
      />
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        {isLoading || !userName || !userEmail ? (
          <>
            <Skeleton className="h-3.5 w-24" />
            <Skeleton className="h-3 w-32" />
          </>
        ) : (
          <>
            <span className="truncate text-body leading-tight font-semibold text-foreground-strong">
              {userName}
            </span>
            <span
              data-testid="account-menu-user-email"
              className="truncate text-body leading-tight text-foreground-body"
            >
              {userEmail}
            </span>
          </>
        )}
      </div>
    </>
  );

  if (!collaborationEnabled || !hasOrgList) {
    return (
      <div className="flex w-full items-center gap-3 px-3 py-3 text-left">
        {profile}
      </div>
    );
  }

  return (
    <Popover open={isOpen} onOpenChange={setIsOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          className="group flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left transition-colors outline-none hover:bg-surface-hover focus-visible:bg-surface-hover data-[state=open]:bg-surface-hover"
          aria-controls={popupId}
          aria-haspopup="true"
          data-testid="account-menu-org-trigger"
        >
          {profile}
          <Icon
            icon={ArrowRight01Icon}
            tone="body"
            className="shrink-0"
            size={16}
            aria-hidden="true"
          />
        </button>
      </PopoverTrigger>

      <PopoverContent
        id={popupId}
        side={isPhone ? "bottom" : "right"}
        align="start"
        sideOffset={isPhone ? 4 : 12}
        variant="menu"
        className="max-h-[var(--radix-popover-content-available-height)] w-64 overflow-y-auto"
        data-testid="account-menu-org-popover"
      >
        <AccountMenuOrgList onSelect={() => setIsOpen(false)} />
      </PopoverContent>
    </Popover>
  );
}
