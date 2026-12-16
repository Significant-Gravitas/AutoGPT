"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ExpertIdentityDetails } from "@/components/molecules/ExpertIdentityDetails/ExpertIdentityDetails";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import {
  AppSidebarTrigger,
  useAppSidebarToggle,
} from "@/components/layout/AppSidebar/components/AppSidebarTrigger/AppSidebarTrigger";
import { cn } from "@/lib/utils";
import { useContext } from "react";
import type { ExpertIdentity } from "../../../useExpertMap";
import { ChatCopyContext } from "../ChatCopyContext";
import { ExpertAvatar } from "./ExpertAvatar/ExpertAvatar";

// Otto's product-facing title when a session carries no expert identity.
const DEFAULT_EXPERT_ROLE = "Head of AI";

export type FloatingControls = "newLayout";

// Below `lg` the sidebar button moves into the chip itself (see
// PlatformChrome) and the files and integrations buttons onto the composer
// (ComposerPanelTab), so the chip stands alone, centred near the top edge.
const floatingControlsClassName: Record<FloatingControls, string> = {
  newLayout: "max-lg:top-2 max-lg:justify-center",
};

const chipButtonClassName = "size-9 shrink-0 rounded-pill";

interface Props {
  expertIdentity?: ExpertIdentity | null;
  /** The roster has not settled yet for an expert-scoped session. */
  isResolvingExpertIdentity?: boolean;
  /** Which layout floats its controls over the chat's top-left corner on
   *  small viewports; the chip lines up with them. */
  floatingControls?: FloatingControls;
}

/** Floats as a translucent chip pinned to the pane's top-left gutter — the
 *  zero-height wrapper keeps it out of the flex flow so messages scroll
 *  underneath. An expert session wears the expert's identity and every other
 *  session is Otto's, so the thread is never anonymous. The identity is a
 *  passive label; the expert's integrations live in the top-right controls.
 *  In the new layout on phones the chip also carries the sidebar button. */
export function ThreadHeader({
  expertIdentity,
  isResolvingExpertIdentity = false,
  floatingControls,
}: Props) {
  // While the roster loads, the chip shows a quiet placeholder rather than
  // Otto's identity, which would be wrong for an expert session.
  const isResolving = isResolvingExpertIdentity && !expertIdentity;
  const name = expertIdentity?.name ?? "Otto";
  const role = expertIdentity?.role ?? DEFAULT_EXPERT_ROLE;
  const jobTitle = expertIdentity?.jobTitle;
  const roleLabel = getExpertTitle(jobTitle, role);
  const hasSidebar = Boolean(useAppSidebarToggle());
  const hasSidebarButton = floatingControls === "newLayout" && hasSidebar;
  // With tasks on, a jump lands a card where the chat's first message sits,
  // so the chip sits a little higher and clears that room.
  const { tasksOn } = useContext(ChatCopyContext);

  return (
    <div data-testid="expert-thread-header" className="relative z-sticky h-0">
      <div
        className={cn(
          "pointer-events-none absolute inset-x-0 top-3 flex justify-start px-4",
          tasksOn && "top-2",
          floatingControls && floatingControlsClassName[floatingControls],
        )}
      >
        <div
          className={cn(
            "pointer-events-auto flex min-w-0 items-center gap-1 rounded-pill border border-border-base/70 bg-surface/75 py-1 pr-5 pl-1.5 shadow-sm backdrop-blur-md max-lg:shadow-md",
            hasSidebarButton && "max-md:pl-1",
          )}
        >
          {hasSidebarButton && (
            <AppSidebarTrigger
              className={cn(chipButtonClassName, "md:hidden")}
            />
          )}
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <div
                  tabIndex={0}
                  aria-label={
                    isResolving
                      ? "Loading expert"
                      : roleLabel
                        ? `${name} — ${roleLabel}`
                        : name
                  }
                  className={cn(
                    "flex min-w-0 items-center gap-2 rounded-pill whitespace-nowrap",
                    hasSidebarButton && "max-md:ml-1.5",
                  )}
                >
                  <ExpertAvatar
                    name={name}
                    avatarUrl={expertIdentity?.avatarUrl ?? null}
                    color={expertIdentity?.color}
                    isAutopilot={!expertIdentity && !isResolving}
                    isLoading={isResolving}
                    size="md"
                  />
                  {isResolving ? (
                    <Skeleton className="h-3.5 w-16 rounded" />
                  ) : (
                    <span className="max-w-[10rem] min-w-0">
                      <ExpertIdentityDetails
                        isOtto={!expertIdentity}
                        name={name}
                        role={role}
                        jobTitle={jobTitle}
                        size="compact"
                      />
                    </span>
                  )}
                </div>
              </TooltipTrigger>
              {isResolving || !roleLabel ? null : (
                <TooltipContent side="bottom">{roleLabel}</TooltipContent>
              )}
            </Tooltip>
          </TooltipProvider>
        </div>
      </div>
    </div>
  );
}
