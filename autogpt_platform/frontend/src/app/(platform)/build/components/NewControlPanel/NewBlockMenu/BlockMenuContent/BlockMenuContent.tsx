"use client";
import React from "react";
import { BlockMenuSearchBar } from "../BlockMenuSearchBar/BlockMenuSearchBar";
import { Separator } from "@/components/atoms/Separator/Separator";
import { BlockMenuDefault } from "../BlockMenuDefault/BlockMenuDefault";
import { BlockMenuSearch } from "../BlockMenuSearch/BlockMenuSearch";
import { useBlockMenuStore } from "../../../../stores/blockMenuStore";
import { useBlockSearchPlan } from "../hooks/useBlockSearchPlan";

export const BlockMenuContent = () => {
  const searchQuery = useBlockMenuStore((state) => state.searchQuery);
  const isSearchOff = useBlockSearchPlan().isOff;
  return (
    <div className="flex h-full w-full flex-col">
      <BlockMenuSearchBar />
      <Separator className="h-[1px] w-full" />
      {searchQuery && !isSearchOff ? <BlockMenuSearch /> : <BlockMenuDefault />}
    </div>
  );
};
