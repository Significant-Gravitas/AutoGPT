import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { beautifyString, cn } from "@/lib/utils";
import { blockMenuButtonBase } from "./style";
import Image from "next/image";
import React, { ButtonHTMLAttributes } from "react";

interface Props extends ButtonHTMLAttributes<HTMLButtonElement> {
  name?: string;
  icon_url?: string;
}

interface IntegrationChipComponent extends React.FC<Props> {
  Skeleton: React.FC;
}

export const IntegrationChip: IntegrationChipComponent = ({
  icon_url,
  name,
  className,
  ...rest
}) => {
  return (
    <button
      type="button"
      className={cn(
        blockMenuButtonBase,
        "flex h-[3.25rem] w-full min-w-0 justify-start gap-2 rounded-lg bg-surface-muted p-2 pr-3 whitespace-normal",
        "hover:cursor-default hover:bg-surface-hover active:bg-surface-hover active:ring-1 active:ring-border-strong",
        className,
      )}
      {...rest}
    >
      <div className="relative h-9 w-9 shrink-0 rounded-lg bg-transparent">
        {icon_url && (
          <Image
            src={icon_url}
            alt="integration-icon"
            fill
            sizes="2.25rem"
            className="w-full object-contain"
          />
        )}
      </div>
      {name && (
        <OverflowText
          value={beautifyString(name)}
          variant="body"
          tone="emphasis"
          className="min-w-0"
          portalTooltip
        />
      )}
    </button>
  );
};

const IntegrationChipSkeleton: React.FC = () => {
  return (
    <Skeleton className="flex h-[3.25rem] w-full min-w-0 rounded-lg">
      <div className="flex w-full gap-2 p-2 pr-3">
        <Skeleton variant="nested" className="h-9 w-12 rounded-lg" />
        <Skeleton
          variant="nested"
          className="h-5 w-24 self-center rounded-sm"
        />
      </div>
    </Skeleton>
  );
};

IntegrationChip.Skeleton = IntegrationChipSkeleton;
