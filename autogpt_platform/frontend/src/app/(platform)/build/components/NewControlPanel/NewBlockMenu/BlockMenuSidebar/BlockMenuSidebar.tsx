import React from "react";
import { MenuItem } from "../MenuItem";
import { useBlockMenuSidebar } from "./useBlockMenuSidebar";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useBlockMenuStore } from "../../../../stores/blockMenuStore";
import { DefaultStateType } from "../types";
import { scrollbarStyles } from "@/components/styles/scrollbars";
import { cn } from "@/lib/utils";

// A row of chips that scrolls sideways in a narrow menu, a column in a wide
// one (the container is BlockMenuContent).
const sidebarLayout = cn(
  scrollbarStyles,
  "flex shrink-0 gap-1 overflow-x-auto px-3 py-2",
  "@2xl:block @2xl:w-fit @2xl:space-y-2 @2xl:overflow-visible @2xl:px-4 @2xl:pt-4 @2xl:pb-0",
);

export const BlockMenuSidebar = () => {
  const { data, setDefaultState, defaultState, isLoading, isError, error } =
    useBlockMenuSidebar();
  const setIntegration = useBlockMenuStore((state) => state.setIntegration);
  if (isLoading) {
    return (
      <div className={sidebarLayout}>
        {Array.from({ length: 6 }).map((_, index) => (
          <Skeleton
            key={index}
            className="h-[2.375rem] w-28 shrink-0 @2xl:h-12 @2xl:w-[12.875rem]"
          />
        ))}
      </div>
    );
  }
  if (isError) {
    return (
      <div className="px-4 pt-4 @2xl:w-fit">
        <ErrorCard
          className="w-full @2xl:w-[12.875rem]"
          isSuccess={false}
          responseError={error || undefined}
          context="block menu"
          httpError={{
            status: data?.status,
            statusText: "Internal Server Error",
            message: (error?.detail as string) || "An error occurred",
          }}
        />
      </div>
    );
  }

  const blockCounts = data?.blockCounts;

  const topLevelMenuItems = [
    {
      name: "Suggestion",
      type: "suggestion",
    },
    {
      name: "All blocks",
      type: "all_blocks",
      number: blockCounts?.all_blocks,
    },
  ];

  const subMenuItems = [
    {
      name: "Input blocks",
      type: "input_blocks",
      number: blockCounts?.input_blocks,
    },
    {
      name: "Action blocks",
      type: "action_blocks",
      number: blockCounts?.action_blocks,
    },
    {
      name: "Output blocks",
      type: "output_blocks",
      number: blockCounts?.output_blocks,
    },
  ];

  const bottomMenuItems = [
    {
      name: "Integrations",
      type: "integrations",
      number: blockCounts?.integrations,
      onClick: () => {
        setDefaultState(DefaultStateType.INTEGRATIONS);
        setIntegration(undefined);
      },
    },
    {
      name: "Marketplace workflows",
      type: "marketplace_agents",
      number: blockCounts?.marketplace_agents,
    },
    {
      name: "My workflows",
      type: "my_agents",
      number: blockCounts?.my_agents,
    },
  ];

  return (
    <div className={sidebarLayout}>
      {topLevelMenuItems.map((item) => (
        <MenuItem
          key={item.type}
          name={item.name}
          number={item.number}
          menuItemType={item.type}
          selected={defaultState === item.type}
          onClick={() => setDefaultState(item.type as DefaultStateType)}
        />
      ))}
      <div className="contents @2xl:ml-[0.5365rem] @2xl:block @2xl:space-y-2 @2xl:border-l @2xl:border-foreground-base/10 @2xl:pl-3">
        {subMenuItems.map((item) => (
          <MenuItem
            key={item.type}
            name={item.name}
            number={item.number}
            menuItemType={item.type}
            className="@2xl:max-w-[11.5339rem]"
            selected={defaultState === item.type}
            onClick={() => setDefaultState(item.type as DefaultStateType)}
          />
        ))}
      </div>
      {bottomMenuItems.map((item) => (
        <MenuItem
          key={item.type}
          name={item.name}
          number={item.number}
          menuItemType={item.type}
          selected={defaultState === item.type}
          onClick={
            item.onClick ||
            (() => setDefaultState(item.type as DefaultStateType))
          }
        />
      ))}
    </div>
  );
};
