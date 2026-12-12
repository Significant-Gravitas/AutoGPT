"use client";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { ArrowTurnBackwardIcon } from "@hugeicons/core-free-icons";
import type { UIMessage } from "ai";
import { useAutoRoutedChip } from "./useAutoRoutedChip";
import { useRoutingSwitch } from "./useRoutingSwitch";

interface Props {
  expertName: string | null;
  messages: UIMessage[];
  hasMoreMessages: boolean;
  isExpertWorking: boolean;
  onStop: () => Promise<unknown>;
}

export function AutoRoutedChip({
  expertName,
  messages,
  hasMoreMessages,
  isExpertWorking,
  onStop,
}: Props) {
  const { canKeepWithOtto, isKeeping, keepWithOtto } = useAutoRoutedChip({
    messages,
    hasMoreMessages,
    isExpertWorking,
    onStop,
  });

  const { isAvailable, isEnabled, isSaving, toggleRouting } =
    useRoutingSwitch();

  return (
    <div
      data-testid="auto-routed-chip"
      className="flex flex-wrap items-center justify-center gap-2 px-4 pt-1.5"
    >
      <Badge variant="info" size="medium">
        Otto sent this to {expertName ?? "an expert"}
      </Badge>
      {canKeepWithOtto ? (
        <Button
          variant="ghost"
          size="xs"
          leadingIcon={ArrowTurnBackwardIcon}
          loading={isKeeping}
          onClick={keepWithOtto}
        >
          Keep it with Otto
        </Button>
      ) : null}
      {isAvailable ? (
        <Button
          variant="ghost"
          size="xs"
          loading={isSaving}
          onClick={toggleRouting}
        >
          {isEnabled
            ? "Turn off automatic routing"
            : "Turn automatic routing back on"}
        </Button>
      ) : null}
    </div>
  );
}
