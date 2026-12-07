"use client";

import {
  ArrowExpandDiagonal01Icon,
  ArrowShrinkIcon,
  Cancel01Icon,
  Clock01Icon,
  ComputerIcon,
  File02Icon,
  PlugSocketIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import type { ContextPanelTab } from "../../../store";
import type { SidePanelFace } from "../useChatSidePanel";

type TabValue = ContextPanelTab | "computer";

interface TabOption {
  value: TabValue;
  label: string;
  icon: IconSvgElement;
}

interface Props {
  face: SidePanelFace;
  showTools: boolean;
  showComputer: boolean;
  onSelect: (value: TabValue) => void;
  onClose: () => void;
  isFullscreen: boolean;
  onToggleFullscreen?: () => void;
}

const FILES: TabOption = { value: "files", label: "Files", icon: File02Icon };
const ACTIVITY: TabOption = {
  value: "activity",
  label: "Activity",
  icon: Clock01Icon,
};
const TOOLS: TabOption = {
  value: "integrations",
  label: "Tools",
  icon: PlugSocketIcon,
};
const COMPUTER: TabOption = {
  value: "computer",
  label: "Computer",
  icon: ComputerIcon,
};

export function SidePanelTabs({
  face,
  showTools,
  showComputer,
  onSelect,
  onClose,
  isFullscreen,
  onToggleFullscreen,
}: Props) {
  const options = [
    ACTIVITY,
    FILES,
    ...(showTools ? [TOOLS] : []),
    ...(showComputer ? [COMPUTER] : []),
  ];
  // A file opened from the list still belongs to the files tab.
  const active = face === "preview" ? "files" : face;

  return (
    <div className="flex h-11 shrink-0 items-center gap-2 border-b border-border-base px-3">
      <div
        role="tablist"
        aria-label="Chat panel"
        className="flex min-w-0 flex-1 items-center gap-0.5 overflow-x-auto"
      >
        {options.map((option) => {
          const selected = option.value === active;
          return (
            <button
              key={option.value}
              type="button"
              role="tab"
              aria-selected={selected}
              onClick={() => onSelect(option.value)}
              className={cn(
                "flex h-7 shrink-0 items-center gap-1.5 rounded-md px-2 text-body-sm font-medium transition-colors duration-fast ease-out focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none",
                selected
                  ? "bg-shell-active text-foreground-strong"
                  : "text-foreground-tertiary hover:bg-shell-hover hover:text-foreground-emphasis",
              )}
            >
              <Icon icon={option.icon} size={15} />
              {option.label}
            </button>
          );
        })}
      </div>
      <div className="flex shrink-0 items-center gap-0.5">
        {onToggleFullscreen && (
          <Button
            variant="ghost"
            size="icon-bar"
            shape="soft"
            leadingIcon={
              isFullscreen ? ArrowShrinkIcon : ArrowExpandDiagonal01Icon
            }
            onClick={onToggleFullscreen}
            aria-label={isFullscreen ? "Exit fullscreen" : "Enter fullscreen"}
          />
        )}
        <Button
          variant="ghost"
          size="icon-bar"
          shape="soft"
          leadingIcon={Cancel01Icon}
          onClick={onClose}
          aria-label="Close panel"
        />
      </div>
    </div>
  );
}
