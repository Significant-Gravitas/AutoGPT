"use client";

import {
  ArrowExpandDiagonal01Icon,
  ArrowShrinkIcon,
  Cancel01Icon,
  Attachment01Icon,
  Clock01Icon,
  ComputerIcon,
  File02Icon,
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
  /** The name of the file that is open, which gets a tab of its own. */
  previewName?: string;
  /** Closes the open file, back to the tab it was opened from. */
  onClosePreview: () => void;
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
const COMPUTER: TabOption = {
  value: "computer",
  label: "Computer",
  icon: ComputerIcon,
};

export function SidePanelTabs({
  face,
  previewName,
  showComputer,
  onSelect,
  onClosePreview,
  onClose,
  isFullscreen,
  onToggleFullscreen,
}: Props) {
  const options = [FILES, ACTIVITY, ...(showComputer ? [COMPUTER] : [])];
  const isPreview = face === "preview";

  return (
    <div className="flex h-11 shrink-0 items-center gap-2 border-b border-border-base px-3">
      <div
        role="tablist"
        aria-label="Chat panel"
        className="flex min-w-0 flex-1 items-center gap-0.5 overflow-x-auto"
      >
        {options.map((option) => {
          const selected = !isPreview && option.value === face;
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
        {isPreview && (
          <div className="flex h-7 min-w-0 items-center rounded-md bg-shell-active pr-0.5 pl-2 text-foreground-strong">
            <button
              type="button"
              role="tab"
              aria-selected
              className="flex min-w-0 items-center gap-1.5 rounded-sm text-body-sm font-medium focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
            >
              <Icon icon={Attachment01Icon} size={15} className="shrink-0" />
              <span className="max-w-40 truncate italic">{previewName}</span>
            </button>
            <Button
              variant="ghost"
              size="icon-xs"
              shape="soft"
              withTooltip={false}
              leadingIcon={Cancel01Icon}
              onClick={onClosePreview}
              aria-label="Close file"
              className="size-6 shrink-0"
            />
          </div>
        )}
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
