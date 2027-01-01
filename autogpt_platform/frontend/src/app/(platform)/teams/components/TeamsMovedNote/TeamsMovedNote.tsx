"use client";

import {
  Cancel01Icon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { useArrivalMarker } from "../../useArrivalMarker";

interface Props {
  canMakeTeams: boolean;
}

/** For someone the old Teams page in Settings sent here (`/teams?moved=1`). */
export function TeamsMovedNote({ canMakeTeams }: Props) {
  const [isShown, setIsShown] = useArrivalMarker("moved");
  if (!isShown) return null;

  return (
    <aside
      aria-label="Teams moved here from Settings"
      className="flex items-start gap-3 rounded-lg border border-border-base bg-surface px-4 py-3"
    >
      <Icon
        icon={InformationCircleIcon}
        size={18}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <Text variant="body" weight="medium">
          Teams moved here from Settings
        </Text>
        <Text variant="small" tone="secondary">
          {canMakeTeams
            ? "Make one with New team. Open a team to change its members and settings."
            : "Join a team here. Open one of yours to see who is in it."}
        </Text>
      </div>
      <Button
        variant="ghost"
        size="icon-sm"
        tone="quiet"
        leadingIcon={Cancel01Icon}
        aria-label="Dismiss"
        className="shrink-0"
        onClick={() => setIsShown(false)}
      />
    </aside>
  );
}
