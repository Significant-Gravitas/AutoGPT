"use client";

import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import type { CSSProperties, ReactNode } from "react";
import { useCopilotViewport } from "./useCopilotViewport";

interface Props {
  children: ReactNode;
}

export function CopilotViewport({ children }: Props) {
  const { visibleHeight } = useCopilotViewport();
  return (
    <SidebarProvider
      defaultOpen={true}
      // The chat column needs a definite, viewport-bound height so its inner
      // `min-h-0` chain lets the messages area, not the page, absorb growth
      // such as the task accordion above the input: the ancestors only set a
      // minimum height. The inset header floats over the chat, so the whole
      // viewport is available. `svh` is the height with the browser's bars
      // showing, but Safari on iPhone can report it as the whole screen, which
      // puts the input behind its bottom toolbar, so the height is also capped
      // at the innerHeight the browser reports; the spare 1px covers that
      // value's rounding to whole pixels.
      className="h-[min(100svh,var(--visible-height,100svh)_+_1px)] min-h-0"
      style={
        visibleHeight === null
          ? undefined
          : ({ "--visible-height": `${visibleHeight}px` } as CSSProperties)
      }
    >
      {children}
    </SidebarProvider>
  );
}
