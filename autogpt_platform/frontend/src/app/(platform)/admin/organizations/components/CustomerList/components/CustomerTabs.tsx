"use client";

import {
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { useEffect, useRef, useState } from "react";
import { type TabID, TABS } from "../helpers";

interface Props {
  tab: TabID;
  /** Undefined until it is known. */
  counts: Record<TabID, number | undefined>;
}

/** The tabs with their counts, scrolled sideways where they don't fit. A side
 * fades while there is more on it, so nothing stays covered at either end. */
export function CustomerTabs({ tab, counts }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [seen, setSeen] = useState<Seen>({ more: "none", underline: "" });
  const shown = [tab, ...TABS.map(({ id }) => counts[id])].join(" ");

  useEffect(() => {
    const box = ref.current;
    if (!box) return;
    showOpenTab(box);
    function look() {
      if (!box) return;
      const next = { more: getMore(box), underline: getUnderline(box) };
      setSeen((last) =>
        last.more === next.more && last.underline === next.underline
          ? last
          : next,
      );
    }
    // Looks once as it starts, too.
    const observer = new ResizeObserver(look);
    observer.observe(box);
    box.querySelectorAll(TAB).forEach((one) => observer.observe(one));
    box.addEventListener("scroll", look, { passive: true });
    return () => {
      observer.disconnect();
      box.removeEventListener("scroll", look);
    };
  }, [shown]);

  return (
    <div
      ref={ref}
      data-testid="customer-tabs"
      data-more={seen.more}
      className="-m-1 min-w-0 overflow-x-auto p-1 data-[more=after]:[mask-image:linear-gradient(to_right,black_calc(100%_-_2rem),transparent)] data-[more=before]:[mask-image:linear-gradient(to_left,black_calc(100%_-_2rem),transparent)] data-[more=both]:[mask-image:linear-gradient(to_right,transparent,black_2rem,black_calc(100%_-_2rem),transparent)]"
    >
      <div className="w-max min-w-full">
        <TabsLineList>
          {TABS.map(({ id, label }) => (
            <TabsLineTrigger key={id} value={id}>
              {[label, counts[id]]
                .filter((part) => part !== undefined)
                .join(" ")}
            </TabsLineTrigger>
          ))}
        </TabsLineList>
      </div>
    </div>
  );
}

const FADE_WIDTH = 32;
const TAB = '[role="tab"]';
const OPEN_TAB = `${TAB}[data-state="active"]`;

interface Seen {
  more: "none" | "before" | "after" | "both";
  /** Where it belongs. The list measures it as it renders, before a new count
   * has made its tab wider, so it has to render once more after that. */
  underline: string;
}

function getUnderline(box: HTMLElement) {
  const tab = box.querySelector<HTMLElement>(OPEN_TAB);
  return tab ? `${tab.offsetLeft} ${tab.offsetWidth}` : "";
}

function getMore(box: HTMLElement): Seen["more"] {
  // Half a pixel may be left over at the end.
  const isBefore = box.scrollLeft > 1;
  const isAfter = box.scrollWidth - box.clientWidth - box.scrollLeft > 1;
  if (isBefore && isAfter) return "both";
  if (isBefore) return "before";
  return isAfter ? "after" : "none";
}

// Sideways only: the page itself stays where it is.
function showOpenTab(box: HTMLElement) {
  const tab = box.querySelector(OPEN_TAB);
  if (!tab || box.scrollWidth <= box.clientWidth) return;
  const seen = box.getBoundingClientRect();
  const { left, right } = tab.getBoundingClientRect();
  if (right > seen.right - FADE_WIDTH) {
    box.scrollLeft += right - seen.right + FADE_WIDTH;
  } else if (left < seen.left + FADE_WIDTH) {
    box.scrollLeft -= seen.left + FADE_WIDTH - left;
  }
}
