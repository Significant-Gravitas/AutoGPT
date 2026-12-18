"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { BaseInput } from "@/components/atoms/Input/BaseInput";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { InfiniteScroll } from "@/components/contextual/InfiniteScroll/InfiniteScroll";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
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
    refetch,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
    openWorkflow,
  } = useOpenWorkflowMenu();

  const isEmpty = !isLoading && !isError && workflows.length === 0;

  return (
    <Popover open={isOpen} onOpenChange={handleOpenChange}>
      <Tooltip delayDuration={100}>
        <TooltipTrigger asChild>
          <PopoverTrigger asChild className="hover:cursor-pointer">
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
        className="absolute flex h-[60vh] w-[28rem] flex-col overflow-hidden rounded-2xl border-none p-0 shadow-sm"
        data-testid="open-workflow-popover"
      >
        <div className="border-border-subtle flex min-h-[3.5625rem] shrink-0 items-center gap-2.5 border-b px-4">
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
            <button
              type="button"
              className="text-body font-medium text-accent-strong hover:underline"
              onClick={() => refetch()}
            >
              Try again
            </button>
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
              <button
                key={workflow.id}
                type="button"
                onClick={() => openWorkflow(workflow)}
                className="flex w-full flex-col items-start gap-0.5 rounded-xl px-3 py-2 text-start hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
              >
                <Text
                  variant="body"
                  weight="medium"
                  as="span"
                  tone="emphasis"
                  className="line-clamp-1"
                >
                  {workflow.name}
                </Text>
                <Text variant="small" as="span" tone="muted">
                  Edited{" "}
                  <RelativeTime date={workflow.updated_at} variant="short" />
                </Text>
              </button>
            ))}
          </InfiniteScroll>
        )}
      </PopoverContent>
    </Popover>
  );
}
