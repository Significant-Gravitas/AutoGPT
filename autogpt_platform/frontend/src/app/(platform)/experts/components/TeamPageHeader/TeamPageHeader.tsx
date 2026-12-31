"use client";

import type { Expert } from "@/app/api/__generated__/models/expert";
import { Text } from "@/components/atoms/Text/Text";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { useHasPlaceChip } from "@/app/(platform)/PlatformChrome/components/PlaceChip/useHasPlaceChip";
import { cn } from "@/lib/utils";
import { useExpertsLabels } from "@/services/experts/experts-label";
import type { ReactNode } from "react";

interface Props {
  experts: Expert[];
  companyName: string | null;
  actions: ReactNode;
}

const AVATAR_CLASS =
  // oxlint-disable-next-line design-system/no-restyle -- ExpertAvatar and AutopilotAvatar have no bordered variant (src/components is P9's)
  "rounded-full border border-border-base ring-2 ring-surface-muted";

// Same motion as the side panel's empty-state tiles: the outer two lean out
// and spread a little further on hover.
const POSITIONS = [
  "left-0 top-1 z-base -rotate-6 group-hover:-translate-x-1 group-hover:-rotate-12",
  "right-0 top-1 z-base rotate-6 group-hover:translate-x-1 group-hover:rotate-12",
];

/** Otto flanked by the first two hires, over the page title and a line on
 *  what the team is for. */
export function TeamPageHeader({ experts, companyName, actions }: Props) {
  const flank = experts.slice(0, 2);
  const labels = useExpertsLabels();
  // On a phone the name stands beside the organization's chip.
  const hasPlaceChip = useHasPlaceChip();

  return (
    <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
      <div className="group flex items-center gap-4">
        <div aria-hidden className="relative h-14 w-24 shrink-0">
          {flank.map((expert, index) => (
            <span
              key={expert.id}
              className={cn(
                "absolute transition-transform duration-300 ease-out motion-reduce:transition-none",
                POSITIONS[index],
              )}
            >
              <ExpertAvatar
                name={expert.name}
                avatarUrl={expert.avatar_url}
                color={expert.color}
                size={44}
                className={AVATAR_CLASS}
              />
            </span>
          ))}
          <span className="absolute top-0 left-1/2 z-raised -translate-x-1/2 transition-transform duration-300 ease-out group-hover:-translate-y-0.5 motion-reduce:transition-none">
            <AutopilotAvatar size={52} className={AVATAR_CLASS} />
          </span>
        </div>
        <div className="flex min-w-0 flex-col gap-0.5">
          <Text
            variant="h4"
            as="h1"
            tone="primary"
            className={cn(hasPlaceChip && "max-md:sr-only")}
          >
            {labels.name}
          </Text>
          <Text variant="body" tone="muted">
            {companyName
              ? `Otto and the experts you can use at ${companyName}.`
              : "Otto and your hired experts, ready to work."}
          </Text>
        </div>
      </div>
      {actions}
    </div>
  );
}
