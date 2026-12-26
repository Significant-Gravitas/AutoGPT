"use client";

import type { ComputerUseStands } from "@/app/api/__generated__/models/computerUseStands";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { PopoverClose } from "@/components/molecules/Popover/Popover";
import { canStopAllowing, describeComputerUse } from "./helpers";
import { useComputerUseRow } from "./useComputerUseRow";

interface Props {
  sessionID: string;
  stands: ComputerUseStands;
  who: string;
  onAllow: () => void;
}

export function ComputerUseRow({ sessionID, stands, who, onAllow }: Props) {
  const { lineRef, isStopping, stopAllowing } = useComputerUseRow(sessionID);

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-y border-border-base py-2">
      <div
        ref={lineRef}
        tabIndex={-1}
        className="min-w-0 flex-1 basis-40 outline-none"
      >
        <Text variant="body" weight="medium" tone="primary">
          Computer use
        </Text>
        <Text variant="body" tone="secondary">
          {describeComputerUse(stands, who)}
        </Text>
      </div>
      {canStopAllowing(stands) ? (
        <Button
          type="button"
          variant="secondary"
          size="small"
          loading={isStopping}
          disabled={isStopping}
          onClick={stopAllowing}
        >
          Stop allowing
        </Button>
      ) : null}
      {stands.how === "refused" ? (
        <PopoverClose asChild>
          <Button
            type="button"
            variant="secondary"
            size="small"
            onClick={onAllow}
          >
            Allow…
          </Button>
        </PopoverClose>
      ) : null}
    </div>
  );
}
