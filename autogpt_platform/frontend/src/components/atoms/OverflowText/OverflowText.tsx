import { Text, type TextProps } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipPortal,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import { useEffect, useRef, useState } from "react";
import { splitForMiddle } from "./helpers";

interface Props extends Omit<TextProps, "children" | "variant"> {
  value: string | ReactNode;
  variant?: TextProps["variant"];
  /** How cut-off text ends: with an ellipsis, or fading out at the edge.
   *  `middle` is for file names: the start fades into an ellipsis and the
   *  last few characters and the extension always stay in view. */
  overflow?: "ellipsis" | "fade" | "middle";
  /** False when the caller shows the full value some other way. */
  tooltip?: boolean;
  /** Render the tooltip at the page root: for text inside a container that
   *  clips its children, which would crop a tooltip rendered in place. */
  portalTooltip?: boolean;
  /** Take the size, weight and colour of the text around it. */
  inherit?: boolean;
}

export function OverflowText({
  value,
  className,
  variant = "body",
  overflow = "ellipsis",
  tooltip = true,
  portalTooltip = false,
  inherit = false,
  ...restProps
}: Props) {
  const elementRef = useRef<HTMLSpanElement | null>(null);
  const tailRef = useRef<HTMLSpanElement | null>(null);
  const [isTruncated, setIsTruncated] = useState(false);

  const middle =
    overflow === "middle" && typeof value === "string"
      ? splitForMiddle(value)
      : null;
  const isSplit = middle !== null;

  function updateTruncation() {
    const element = elementRef.current;

    if (!element) {
      return;
    }

    // A split name is cut when its two parts do not fit the row. Measured
    // against the row rather than the head's own box, which is narrower
    // while the ellipsis is showing and would keep the cut after the name
    // fits again.
    const tail = tailRef.current;
    const row = element.parentElement;
    const needed = tail
      ? element.scrollWidth + tail.offsetWidth
      : element.scrollWidth;
    const available = tail && row ? row.clientWidth : element.clientWidth;

    // Widths are rounded to whole pixels, so text that fits a fractional
    // width exactly can read as one pixel over. The fade and the middle cut
    // are drawn from this state, so they wait for a real overflow; a plain
    // ellipsis, which a name too short to split also gets, is drawn by the
    // browser on any overflow, and its tooltip has to follow it.
    const tolerance = overflow === "fade" || tail ? 1 : 0;
    setIsTruncated(needed - available > tolerance);
  }

  function setupResizeListener() {
    function handleResize() {
      updateTruncation();
    }

    window.addEventListener("resize", handleResize);

    return function cleanupResizeListener() {
      window.removeEventListener("resize", handleResize);
    };
  }

  function setupObserver() {
    const element = elementRef.current;

    if (!element || typeof ResizeObserver === "undefined") {
      return undefined;
    }

    function handleResizeObserver() {
      updateTruncation();
    }

    const observer = new ResizeObserver(handleResizeObserver);

    observer.observe(element);
    // A split name's head keeps its size while the row around it changes.
    if (isSplit && element.parentElement) {
      observer.observe(element.parentElement);
    }

    return function disconnectObserver() {
      observer.disconnect();
    };
  }

  useEffect(() => {
    if (typeof value === "string") updateTruncation();
  }, [value]);

  useEffect(setupResizeListener, []);
  // The measured element is another one for a split name, and it is
  // mounted again when the tooltip wrapper comes or goes.
  const hasTooltipWrapper = isTruncated && tooltip;
  useEffect(setupObserver, [isSplit, hasTooltipWrapper]);

  function renderLabel(text: string | ReactNode) {
    if (inherit) {
      return (
        <span data-slot="overflow-text-label" className={className}>
          {text}
        </span>
      );
    }
    return (
      <Text
        data-slot="overflow-text-label"
        variant={variant}
        as="span"
        className={className}
        {...restProps}
      >
        {text}
      </Text>
    );
  }

  const content = middle ? (
    <span
      data-slot="overflow-text"
      data-truncated={isTruncated}
      className="flex min-w-0 whitespace-nowrap"
    >
      {/* The name in one piece for screen readers and text queries; the
          pieces drawn beside it are only how it looks. */}
      <span className="sr-only">{value}</span>
      {/* Clips the kept end too when the row is narrower than it. Each piece
          is its own line, which would drop a space at the cut ("report
          (1).pdf"), so the pieces keep their spaces. */}
      <span aria-hidden className="flex min-w-0 overflow-hidden">
        <span
          ref={elementRef}
          data-truncated={isTruncated}
          className="min-w-0 overflow-hidden whitespace-pre data-[truncated=true]:mask-r-from-60%"
        >
          {renderLabel(middle.head)}
        </span>
        {isTruncated && <span className="shrink-0">{renderLabel("…")}</span>}
        <span ref={tailRef} className="shrink-0 whitespace-pre">
          {renderLabel(middle.tail)}
        </span>
      </span>
    </span>
  ) : (
    <span
      ref={elementRef}
      data-slot="overflow-text"
      data-truncated={isTruncated}
      className={cn(
        "block min-w-0 overflow-hidden whitespace-nowrap",
        // A name too short to split still says it was cut.
        (overflow === "ellipsis" || overflow === "middle") && "text-ellipsis",
        // Important: a parent that truncates its last child would bring the
        // ellipsis back.
        overflow === "fade" &&
          "!text-clip data-[truncated=true]:mask-r-from-80%",
      )}
    >
      {renderLabel(value)}
    </span>
  );

  const tooltipContent = (
    <TooltipContent data-slot="overflow-text-tooltip">
      {typeof value === "string" ? (
        <p data-slot="overflow-text-tooltip-text">{value}</p>
      ) : (
        value
      )}
    </TooltipContent>
  );

  if (hasTooltipWrapper) {
    return (
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger asChild>{content}</TooltipTrigger>
          {portalTooltip ? (
            <TooltipPortal>{tooltipContent}</TooltipPortal>
          ) : (
            tooltipContent
          )}
        </Tooltip>
      </TooltipProvider>
    );
  }

  return content;
}
