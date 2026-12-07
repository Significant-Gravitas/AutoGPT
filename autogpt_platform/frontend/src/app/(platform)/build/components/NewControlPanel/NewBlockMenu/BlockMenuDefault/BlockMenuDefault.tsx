import React from "react";

import { Separator } from "@/components/atoms/Separator/Separator";
import { BlockMenuDefaultContent } from "../BlockMenuDefaultContent/BlockMenuDefaultContent";
import { BlockMenuSidebar } from "../BlockMenuSidebar/BlockMenuSidebar";

// Wide (@2xl, 672px): the categories are a column beside the list. Narrower:
// they are a row of chips above it, and the list takes the full width.
export const BlockMenuDefault = () => {
  return (
    <div className="flex min-h-0 flex-1 flex-col @2xl:flex-row @2xl:overflow-y-auto">
      <BlockMenuSidebar />
      <Separator className="h-px w-full @2xl:h-full @2xl:w-px" />
      <BlockMenuDefaultContent />
    </div>
  );
};
