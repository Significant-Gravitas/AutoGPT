"use client";

import * as React from "react";
import * as ScrollAreaPrimitive from "@radix-ui/react-scroll-area";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { cn } from "@/lib/utils";
import { ArrowUp02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { duration, ease } from "@/components/styles/motion";

interface ScrollAreaProps
  extends React.ComponentPropsWithoutRef<typeof ScrollAreaPrimitive.Root> {
  orientation?: "vertical" | "horizontal" | "both";
  showScrollToTop?: boolean;
}

const ScrollArea = React.forwardRef<
  React.ElementRef<typeof ScrollAreaPrimitive.Root>,
  ScrollAreaProps
>(
  (
    {
      className,
      children,
      orientation = "vertical",
      showScrollToTop = false,
      ...props
    },
    ref,
  ) => {
    const viewportRef = React.useRef<HTMLDivElement | null>(null);
    const reduceMotion = useReducedMotion();
    const fabVisible = useScrolledPastThreshold(viewportRef, {
      enabled: showScrollToTop,
      threshold: 200,
    });

    function scrollToTop() {
      viewportRef.current?.scrollTo({
        top: 0,
        behavior: reduceMotion ? "auto" : "smooth",
      });
    }

    return (
      <ScrollAreaPrimitive.Root
        ref={ref}
        data-slot="scroll-area"
        className={cn("relative", className)}
        {...props}
      >
        <ScrollAreaPrimitive.Viewport
          ref={viewportRef}
          data-slot="scroll-area-viewport"
          // `!` outranks the overflow Radix writes inline on the viewport.
          className={cn(
            // oxlint-disable-next-line design-system/no-arbitrary-values -- follows the root's radius; Tailwind has no rounded-inherit
            "h-full w-full rounded-[inherit]",
            orientation === "vertical"
              ? // Radix wraps viewport children in `display: table; min-width: 100%`,
                // which expands to unbreakable content width instead of letting flex
                // items and `truncate` shrink to narrow viewports (e.g. 390px mobile).
                "!overflow-x-hidden [&>div]:!block [&>div]:w-full"
              : "!overflow-x-scroll",
            orientation === "horizontal"
              ? "!overflow-y-hidden"
              : "!overflow-y-scroll",
          )}
        >
          {children}
        </ScrollAreaPrimitive.Viewport>
        {orientation !== "horizontal" && <ScrollBar />}
        {orientation !== "vertical" && <ScrollBar orientation="horizontal" />}
        <ScrollAreaPrimitive.Corner data-slot="scroll-area-corner" />
        {showScrollToTop && (
          <ScrollToTopFab visible={fabVisible} onClick={scrollToTop} />
        )}
      </ScrollAreaPrimitive.Root>
    );
  },
);
ScrollArea.displayName = "ScrollArea";

const ScrollBar = React.forwardRef<
  React.ElementRef<typeof ScrollAreaPrimitive.ScrollAreaScrollbar>,
  React.ComponentPropsWithoutRef<typeof ScrollAreaPrimitive.ScrollAreaScrollbar>
>(({ className, orientation = "vertical", ...props }, ref) => (
  <ScrollAreaPrimitive.ScrollAreaScrollbar
    ref={ref}
    orientation={orientation}
    data-slot="scroll-area-scrollbar"
    className={cn(
      "flex touch-none transition-colors select-none",
      orientation === "vertical" &&
        "h-full w-2.5 border-l border-l-transparent p-px",
      orientation === "horizontal" &&
        "h-2.5 flex-col border-t border-t-transparent p-px",
      className,
    )}
    {...props}
  >
    <ScrollAreaPrimitive.ScrollAreaThumb
      data-slot="scroll-area-thumb"
      className="relative flex-1 rounded-pill bg-surface-active"
    />
  </ScrollAreaPrimitive.ScrollAreaScrollbar>
));
ScrollBar.displayName = "ScrollBar";

function useScrolledPastThreshold(
  viewportRef: React.RefObject<HTMLDivElement | null>,
  { enabled, threshold }: { enabled: boolean; threshold: number },
) {
  const [visible, setVisible] = React.useState(false);

  React.useEffect(() => {
    if (!enabled) return;
    const viewport = viewportRef.current;
    if (!viewport) return;

    function update() {
      // TS can't narrow the captured `viewport` inside a nested closure, so
      // keep the guard — the outer early-return still covers runtime.
      if (!viewport) return;
      setVisible(viewport.scrollTop > threshold);
    }

    update();
    viewport.addEventListener("scroll", update, { passive: true });
    return () => viewport.removeEventListener("scroll", update);
  }, [enabled, threshold, viewportRef]);

  return visible;
}

interface ScrollToTopFabProps {
  visible: boolean;
  onClick: () => void;
}

function ScrollToTopFab({ visible, onClick }: ScrollToTopFabProps) {
  const reduceMotion = useReducedMotion();

  return (
    <AnimatePresence>
      {visible && (
        <motion.button
          type="button"
          onClick={onClick}
          aria-label="Scroll to top"
          className="absolute bottom-6 left-1/2 z-floating flex h-11 w-11 -translate-x-1/2 items-center justify-center rounded-pill bg-action text-action-foreground shadow-md transition-colors hover:bg-action/90 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2"
          initial={
            reduceMotion ? { opacity: 0 } : { opacity: 0, scale: 0.95, y: 8 }
          }
          animate={
            reduceMotion ? { opacity: 1 } : { opacity: 1, scale: 1, y: 0 }
          }
          exit={
            reduceMotion ? { opacity: 0 } : { opacity: 0, scale: 0.95, y: 8 }
          }
          transition={{ duration: duration.fast, ease: ease.out }}
        >
          <Icon icon={ArrowUp02Icon} size={20} />
        </motion.button>
      )}
    </AnimatePresence>
  );
}

export { ScrollArea, ScrollBar };
