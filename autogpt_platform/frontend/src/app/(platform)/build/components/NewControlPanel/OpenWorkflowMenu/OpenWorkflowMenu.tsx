"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { BaseInput } from "@/components/atoms/Input/BaseInput";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Separator } from "@/components/atoms/Separator/Separator";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { InfiniteScroll } from "@/components/contextual/InfiniteScroll/InfiniteScroll";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { FolderOpenIcon, Search01Icon } from "@hugeicons/core-free-icons";
import { ControlPanelButton } from "../ControlPanelButton";
import { useOpenWorkflowMenu } from "./useOpenWorkflowMenu";

export function OpenWorkflowMenu() {
  const {
    isOpen,
    handleOpenChange,
    searchQuery,
    setSearchQuery,
    isSearching,
    workflows,
    isLoading,
    isError,
    isEmpty,
    refetch,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
    openWorkflow,
  } = useOpenWorkflowMenu();

  return (
    <Popover open={isOpen} onOpenChange={handleOpenChange}>
      <Tooltip delayDuration={100}>
        <TooltipTrigger asChild>
          <PopoverTrigger asChild>
            <ControlPanelButton
              aria-label="Open workflow"
              data-testid="open-workflow-control-button"
              selected={isOpen}
              className="rounded-none"
            >
              <Icon icon={FolderOpenIcon} className="size-5" aria-hidden />
            </ControlPanelButton>
          </PopoverTrigger>
        </TooltipTrigger>
        <TooltipContent side="right">Open workflow</TooltipContent>
      </Tooltip>

      <PopoverContent
        side="right"
        align="start"
        sideOffset={16}
        variant="menu"
        aria-label="Open workflow"
        className="absolute flex h-[60vh] max-h-[var(--radix-popover-content-available-height)] w-[28rem] max-w-[var(--radix-popover-content-available-width)] flex-col overflow-hidden"
        data-testid="open-workflow-popover"
      >
        <div className="flex min-h-[3.5625rem] shrink-0 items-center gap-2.5 px-4">
          <Icon
            icon={Search01Icon}
            tone="body"
            className="size-5"
            aria-hidden
          />
          <BaseInput
            type="text"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="Search your workflows"
            aria-label="Search your workflows"
            variant="bare"
            autoFocus
          />
        </div>
        <Separator />

        {isLoading || isSearching ? (
          <div className="flex flex-col gap-2 p-4">
            {Array.from({ length: 5 }).map((_, index) => (
              <Skeleton key={index} className="h-12 w-full rounded-xl" />
            ))}
          </div>
        ) : isError ? (
          <div className="flex flex-col items-start gap-2 p-4">
            <Text variant="body" tone="body">
              Your workflows could not be loaded.
            </Text>
            <Button
              type="button"
              variant="secondary"
              size="small"
              onClick={() => refetch()}
            >
              Try again
            </Button>
          </div>
        ) : isEmpty ? (
          <div className="p-4">
            <Text variant="body" tone="muted">
              {searchQuery.trim()
                ? "No workflows match that search."
                : "You have no saved workflows yet."}
            </Text>
          </div>
        ) : (
          <InfiniteScroll
            isFetchingNextPage={isFetchingNextPage}
            fetchNextPage={fetchNextPage}
            hasNextPage={hasNextPage}
            className="flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto p-2"
          >
            {workflows.map((workflow) => (
              <Button
                key={workflow.id}
                type="button"
                variant="ghost"
                size="small"
                shape="rounded"
                className="h-auto w-full justify-start"
                onClick={() => openWorkflow(workflow)}
              >
                <span className="flex min-w-0 flex-1 flex-col gap-0.5 text-start">
                  <Text
                    variant="body"
                    weight="medium"
                    as="span"
                    tone="emphasis"
                    className="truncate"
                  >
                    {workflow.name}
                  </Text>
                  <Text variant="small" as="span" tone="muted">
                    Edited{" "}
                    <RelativeTime date={workflow.updated_at} variant="short" />
                  </Text>
                </span>
              </Button>
            ))}
          </InfiniteScroll>
        )}
      </PopoverContent>
    </Popover>
  );
}
