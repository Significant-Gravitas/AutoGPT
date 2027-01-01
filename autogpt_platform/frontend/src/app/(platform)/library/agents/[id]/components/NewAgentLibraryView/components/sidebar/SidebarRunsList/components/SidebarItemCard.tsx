"use client";

import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import React from "react";

interface Props {
  title: string;
  description?: React.ReactNode;
  descriptionTitle?: string;
  icon?: React.ReactNode;
  selected?: boolean;
  onClick?: () => void;
  actions?: React.ReactNode;
  badge?: React.ReactNode;
  testID?: string;
}

export function SidebarItemCard({
  title,
  description,
  descriptionTitle,
  icon,
  selected,
  onClick,
  actions,
  badge,
  testID,
}: Props) {
  return (
    <div
      className={cn(
        "w-full cursor-pointer rounded-large border border-border-base bg-surface p-3 text-left ring-1 ring-transparent transition-all duration-150 hover:scale-[1.01] hover:bg-surface-muted/50",
        selected ? "border-action ring-action" : undefined,
      )}
      onClick={onClick}
      data-testid={testID}
    >
      <div className="flex min-w-0 items-center justify-start gap-3">
        {icon}
        <div className="flex min-w-0 flex-1 flex-col items-start justify-between gap-0">
          <Text
            variant="body"
            weight="medium"
            className="block w-full [overflow-wrap:anywhere]"
          >
            {title}
          </Text>
          <div className="flex w-full min-w-0 items-center gap-2">
            <Text
              variant="body"
              leading="5"
              tone="muted"
              className="min-w-0 flex-1 truncate"
              title={descriptionTitle}
            >
              {description}
            </Text>
            {badge ? <div className="shrink-0">{badge}</div> : null}
          </div>
        </div>
        {actions ? (
          <div onClick={(e) => e.stopPropagation()}>{actions}</div>
        ) : null}
      </div>
    </div>
  );
}
