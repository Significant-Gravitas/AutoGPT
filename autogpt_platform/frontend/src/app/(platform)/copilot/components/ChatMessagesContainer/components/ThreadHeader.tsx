"use client";

import {
  AppSidebarTrigger,
  useAppSidebarToggle,
} from "@/components/layout/AppSidebar/components/AppSidebarTrigger/AppSidebarTrigger";
import { cn } from "@/lib/utils";
import type { ExpertIdentity } from "../../../useExpertMap";
import { ThreadIdentity } from "./ThreadIdentity";

export type FloatingControls = "newLayout";

// From `lg` up the chat's header bar names the thread instead (ChatHeaderBar).
// Below `lg` the sidebar button moves into the chip itself (see
// PlatformChrome) and the files and integrations buttons onto the composer
// (ComposerPanelTab), so the chip stands alone, centred near the top edge.
const floatingControlsClassName: Record<FloatingControls, string> = {
  newLayout: "max-lg:top-2 max-lg:justify-center lg:hidden",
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
  const hasSidebar = Boolean(useAppSidebarToggle());
  const hasSidebarButton = floatingControls === "newLayout" && hasSidebar;

  return (
    <div data-testid="expert-thread-header" className="relative z-sticky h-0">
      <div
        className={cn(
          "pointer-events-none absolute inset-x-0 top-3 flex justify-start px-4",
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
          <ThreadIdentity
            expertIdentity={expertIdentity}
            isResolvingExpertIdentity={isResolvingExpertIdentity}
            className={cn(hasSidebarButton && "max-md:ml-1.5")}
          />
        </div>
      </div>
    </div>
  );
}
