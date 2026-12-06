"use client";

import type { ReactNode } from "react";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { HomeTasksSkeleton } from "./components/HomeTasksSkeleton/HomeTasksSkeleton";
import { HomeTasksContent } from "./components/HomeTasksContent/HomeTasksContent";
import type { HomeTasksView } from "./types";
import type { HomeTasksCallbacks } from "./handlerTypes";

interface Props extends HomeTasksCallbacks {
  view: HomeTasksView | null;
  status?: "loading" | "error" | "ready";
  onRetry?: () => void;
  /** Rows no card asks (the old Home's rows), drawn under the card; told
   *  whether a card above them is waiting on an answer. */
  attention?: (hasCardAbove: boolean) => ReactNode;
}

/** Home under the message box: one card at a time, the team, finished work.
 *  Presentational: the data layer maps the feed onto `view` and wires the
 *  callbacks. The section is a size container, so the card's two panes
 *  follow Home's own width, not the window's. */
export function HomeTasks({
  view,
  status = "ready",
  onRetry,
  attention,
  ...callbacks
}: Props) {
  return (
    <section
      aria-label="Your tasks"
      className="@container relative px-4 pt-6 pb-8 text-left sm:px-5"
    >
      <div className="relative mx-auto w-full max-w-[60rem]">
        {status === "loading" ? (
          <HomeTasksSkeleton />
        ) : status === "error" || !view ? (
          <ErrorCard
            context="your tasks"
            httpError={{ message: "Your tasks could not be loaded" }}
            onRetry={onRetry}
          />
        ) : (
          <HomeTasksContent
            view={view}
            callbacks={callbacks}
            attention={attention}
          />
        )}
      </div>
    </section>
  );
}
