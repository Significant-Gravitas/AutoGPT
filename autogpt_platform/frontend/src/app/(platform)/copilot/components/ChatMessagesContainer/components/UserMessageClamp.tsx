import { cn } from "@/lib/utils";
import { useLayoutEffect, useRef, useState } from "react";

// The toggle's colours: on the person's dark bubble, or on the page.
const TOGGLE_SURFACES = {
  bubble: "text-foreground-disabled hover:text-foreground-inverse",
  page: "text-foreground-tertiary hover:text-foreground-strong",
} as const;

interface Props {
  children: React.ReactNode;
  trailing?: React.ReactNode;
  surface?: keyof typeof TOGGLE_SURFACES;
}

export function UserMessageClamp({
  children,
  trailing,
  surface = "bubble",
}: Props) {
  const contentRef = useRef<HTMLDivElement>(null);
  const [isOverflowing, setIsOverflowing] = useState(false);
  const [expanded, setExpanded] = useState(false);

  useLayoutEffect(() => {
    const el = contentRef.current;
    if (!el || expanded) return;
    setIsOverflowing(el.scrollHeight > el.clientHeight + 1);
  }, [expanded, children]);

  const showToggle = isOverflowing || expanded;

  return (
    <div>
      <div ref={contentRef} className={expanded ? undefined : "line-clamp-6"}>
        {children}
      </div>
      {(showToggle || trailing) && (
        <div className="mt-1 flex flex-wrap items-center gap-2">
          {showToggle && (
            <button
              type="button"
              className={cn(
                "text-caption font-medium hover:underline",
                TOGGLE_SURFACES[surface],
              )}
              onClick={() => setExpanded(!expanded)}
            >
              {expanded ? "Show less" : "Read more"}
            </button>
          )}
          {trailing}
        </div>
      )}
    </div>
  );
}
