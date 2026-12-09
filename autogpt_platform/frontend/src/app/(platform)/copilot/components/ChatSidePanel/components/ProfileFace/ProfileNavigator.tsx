"use client";

import type { ReactNode } from "react";
import { SlideSwap } from "@/components/molecules/SlideSwap/SlideSwap";
import { usePanelStack } from "../PanelStack/usePanelStack";
import type { ProfileData, ProfileStackView } from "./helpers";
import { ProfileStackPage } from "./ProfileStackPage";
import { ProfileView } from "./ProfileView";

interface Props {
  profile: ProfileData;
  needsYou?: ReactNode;
  /** Back from the profile's root to the panel's tabs. */
  onBack?: () => void;
}

/** The profile with its drill-in views: the root at the bottom of the stack,
 *  lists and details pushed over it, each a step back from the one below. */
export function ProfileNavigator({ profile, needsYou, onBack }: Props) {
  const { rootRef, viewRef, current, viewKey, direction, push, pop } =
    usePanelStack<ProfileStackView>();

  return (
    <div ref={rootRef}>
      <SlideSwap viewKey={viewKey} direction={direction}>
        <div ref={viewRef} data-view-key={viewKey}>
          {current ? (
            <ProfileStackPage
              view={current}
              profile={profile}
              push={push}
              pop={pop}
            />
          ) : (
            <ProfileView
              profile={profile}
              onOpenList={(kind) => push({ kind })}
              onOpenIntegrations={
                profile.expertId
                  ? () => push({ kind: "integrations" })
                  : undefined
              }
              onBack={onBack}
              needsYou={needsYou}
            />
          )}
        </div>
      </SlideSwap>
    </div>
  );
}
