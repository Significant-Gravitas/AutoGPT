"use client";

import { useEffect, useRef, useState } from "react";
import { isKey } from "@/lib/keyboard";
import { isEscapeForStack } from "./helpers";

interface Entry<View> {
  key: string;
  view: View;
  /** Where the view under this one was scrolled to when this was pushed. */
  scrollBelow: number;
}

interface PendingRestore {
  key: string;
  top: number;
}

const ROOT_KEY = "root";

/** A drill-in stack for a panel face: the face's own root sits under it,
 *  each row can push a view on top and back pops one level. A pushed view
 *  starts at the top; going back finds the view below where it was left.
 *  Escape pops one level while a pushed view is showing. */
export function usePanelStack<View>() {
  const rootRef = useRef<HTMLDivElement>(null);
  const nextKey = useRef(0);
  const pendingRestore = useRef<PendingRestore | null>(null);
  const [entries, setEntries] = useState<Entry<View>[]>([]);
  const [direction, setDirection] = useState<"forward" | "back">("forward");

  function getScroller() {
    return rootRef.current?.closest<HTMLElement>("[data-panel-scroll]") ?? null;
  }

  function push(view: View) {
    nextKey.current += 1;
    const key = `view-${nextKey.current}`;
    const scroller = getScroller();
    const scrollBelow = scroller?.scrollTop ?? 0;
    pendingRestore.current = null;
    scroller?.scrollTo({ top: 0, behavior: "smooth" });
    setDirection("forward");
    setEntries((current) => [...current, { key, view, scrollBelow }]);
  }

  function pop() {
    const top = entries.at(-1);
    if (!top) return;
    pendingRestore.current = {
      key: entries.at(-2)?.key ?? ROOT_KEY,
      top: top.scrollBelow,
    };
    setDirection("back");
    setEntries((current) => current.slice(0, -1));
  }

  /** Drops every pushed view, e.g. when the face it belongs to is left. */
  function reset() {
    setEntries([]);
  }

  /** On the element each view renders into: once the view a pop returned
   *  to is in place, its scroll position comes back. */
  function viewRef(node: HTMLElement | null) {
    const pending = pendingRestore.current;
    if (!node || !pending || node.dataset.viewKey !== pending.key) return;
    pendingRestore.current = null;
    const scroller = getScroller();
    if (scroller) scroller.scrollTop = pending.top;
  }

  const depth = entries.length;
  useEffect(() => {
    if (depth === 0) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (!isKey(event, "Escape") || event.defaultPrevented) return;
      const panel = rootRef.current?.closest("[data-chat-side-panel]");
      if (!isEscapeForStack(panel ?? null, document.activeElement)) return;
      event.preventDefault();
      pop();
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  });

  const top = entries.at(-1) ?? null;

  return {
    rootRef,
    viewRef,
    current: top?.view ?? null,
    viewKey: top?.key ?? ROOT_KEY,
    direction,
    push,
    pop,
    reset,
  };
}

export type PanelStack<View> = ReturnType<typeof usePanelStack<View>>;
