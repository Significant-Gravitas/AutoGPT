import { useState } from "react";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { cn } from "@/lib/utils";
import { useIsMobile } from "../../../../useIsMobile";
import { CHIP_CLASS } from "../../../ChatInput/helpers";
import { TeamChip } from "./TeamChip";
import type { ChatDestination } from "../../chatPlace";
import { useChatPlaces } from "./useChatPlaces";
import { useIsOffScreen } from "./useIsOffScreen";

interface Args {
  destination: ChatDestination;
  onSelect: (teamID: string | null) => void;
  composerID: string;
  /** The person may pick another place. The place itself is known, and the
   *  line names it, either way. */
  canChange: boolean;
  /** A chat is being created: the chip stays, and takes no other pick. */
  isCreating: boolean;
  /** The organization's teams are on their way. */
  isLoading: boolean;
  /** The greeting's sentence is on screen to hold the chip. */
  hasSentence: boolean;
}

// Home's team chip: in the greeting's sentence, and in the composer while the
// sentence is out of sight on a phone or isn't there at all.
export function useHomeTeamChip({
  destination,
  onSelect,
  composerID,
  canChange,
  isCreating,
  isLoading,
  hasSentence,
}: Args) {
  const places = useChatPlaces(destination);
  const isMobile = useIsMobile();
  const [isComposerChipOpen, setIsComposerChipOpen] = useState(false);
  const { ref, isOffScreen } = useIsOffScreen(isComposerChipOpen);
  const team = places?.place?.team;
  const pickable =
    canChange && places && team
      ? {
          team,
          teams: places.teams,
          organizationName: places.organizationName,
        }
      : null;
  const isInComposer = !hasSentence || (isMobile && isOffScreen);

  return {
    isInOrganization: places !== null,
    place: places?.place ?? null,
    canChange: pickable !== null,
    sentenceChipRef: ref,
    sentenceChip: pickable ? (
      <TeamChip
        key={destination.organizationID}
        {...pickable}
        onSelect={onSelect}
        composerID={composerID}
        isDisabled={isCreating}
      />
    ) : places && isLoading ? (
      <span
        role="status"
        aria-label="Loading teams"
        className={cn(CHIP_CLASS, "ml-0")}
      >
        <Skeleton className="size-6 rounded-md" />
        <Skeleton className="h-3 w-16" />
      </span>
    ) : undefined,
    composerChip:
      pickable && isInComposer ? (
        <TeamChip
          key={destination.organizationID}
          {...pickable}
          onSelect={onSelect}
          composerID={composerID}
          isDisabled={isCreating}
          onOpenChange={setIsComposerChipOpen}
          className="ml-0 max-w-[min(10rem,calc(100vw-13rem))]"
        />
      ) : undefined,
  };
}
