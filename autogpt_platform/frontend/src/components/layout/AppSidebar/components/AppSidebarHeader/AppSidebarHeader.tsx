"use client";

import { AutoGPTLogo } from "@/components/atoms/AutoGPTLogo/AutoGPTLogo";
import {
  SidebarHeader,
  useSidebar,
} from "@/components/molecules/Sidebar/Sidebar";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
  TooltipPortal,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";
import Link from "next/link";
import { SidebarLeftIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { SidebarSearch } from "../SidebarSearch/SidebarSearch";

export function AppSidebarHeader() {
  const { state, toggleSidebar } = useSidebar();
  const isCollapsed = state === "collapsed";

  const toggleButton = (
    <Tooltip inheritDelay>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-label={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          onClick={toggleSidebar}
          className={cn(
            "size-8 shrink-0 items-center justify-center rounded-md transition-colors hover:bg-surface-active max-md:size-10",
            isCollapsed
              ? "absolute inset-0 hidden group-focus-within:flex group-hover:flex group-data-[resizing=true]/sidebar-wrapper:!hidden"
              : "flex",
          )}
        >
          <Icon
            icon={SidebarLeftIcon}
            tone="emphasis-soft"
            className="size-4 group-data-[collapsible=icon]:size-4.5 max-md:size-5"
          />
        </button>
      </TooltipTrigger>
      <TooltipPortal>
        <TooltipContent side="right">
          {isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
        </TooltipContent>
      </TooltipPortal>
    </Tooltip>
  );

  return (
    <SidebarHeader
      surface="muted"
      className="sticky top-0 z-raised mb-1 flex shrink-0 animate-fade-in"
    >
      <div className="flex w-full flex-col">
        <div className="flex w-full items-center justify-between">
          <div
            className={cn(
              "relative flex items-center",
              isCollapsed && "size-8 shrink-0",
            )}
          >
            <Link
              href="/home"
              aria-label="AutoGPT"
              className={cn(
                "flex items-center",
                isCollapsed &&
                  "size-8 items-center justify-center group-focus-within:hidden group-hover:hidden group-data-[resizing=true]/sidebar-wrapper:!flex",
              )}
            >
              {isCollapsed ? (
                <AutoGPTLogo
                  hideText
                  viewBox="47 -1 42 42"
                  className="size-7"
                />
              ) : (
                <AutoGPTLogo className="-mt-1 ml-2.5 h-7 w-auto max-md:mt-2 max-md:h-9" />
              )}
            </Link>
            {isCollapsed ? toggleButton : null}
          </div>

          {isCollapsed ? null : (
            <div className="flex shrink-0 items-center gap-1 opacity-(--sidebar-label-opacity)">
              <SidebarSearch />
              {toggleButton}
            </div>
          )}
        </div>

        {/* The rail's search sits under the logo. Its row opens as the sidebar
          settles, so the links below slide down instead of jumping. */}
        <div className="grid grid-rows-[0fr] transition-[grid-template-rows] duration-slower ease-out group-data-[collapsible=icon]:grid-rows-[1fr] motion-reduce:transition-none">
          <div className="overflow-hidden">
            {isCollapsed ? (
              <div className="pt-2">
                <SidebarSearch />
              </div>
            ) : null}
          </div>
        </div>
      </div>
    </SidebarHeader>
  );
}
