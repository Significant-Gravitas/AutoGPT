import { Text, type TextProps } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import { useEffect, useRef, useState } from "react";

interface Props extends Omit<TextProps, "children" | "variant"> {
  value: string | ReactNode;
  variant?: TextProps["variant"];
  /** How cut-off text ends: with an ellipsis, or fading out at the edge.
   *  `middle` is for file names: the start fades into an ellipsis and the
   *  last few characters and the extension always stay in view. */
  overflow?: "ellipsis" | "fade" | "middle";
  /** False when the caller shows the full value some other way. */
  tooltip?: boolean;
  /** Take the size, weight and colour of the text around it. */
  inherit?: boolean;
}

// How many characters before the extension a `middle` cut keeps in view.
const KEPT_BEFORE_EXTENSION = 3;
const LONGEST_EXTENSION = 6;

/** Splits a file name into the part that may be cut and the end that stays:
 *  "quarterly-report-final.png" gives "quarterly-report-fi" and "nal.png". */
function splitForMiddle(name: string) {
  const dot = name.lastIndexOf(".");
  const hasExtension = dot > 0 && name.length - dot - 1 <= LONGEST_EXTENSION;
  const stemEnd = hasExtension ? dot : name.length;
  const cut = stemEnd - KEPT_BEFORE_EXTENSION;
  if (cut <= 0) return null;
  return { head: name.slice(0, cut), tail: name.slice(cut) };
}

export function OverflowText({
  value,
  className,
  variant = "body",
  overflow = "ellipsis",
  tooltip = true,
  inherit = false,
  ...restProps
}: Props) {
  const elementRef = useRef<HTMLSpanElement | null>(null);
  const [isTruncated, setIsTruncated] = useState(false);

  function updateTruncation() {
    const element = elementRef.current;

    if (!element) {
      return;
    }

    // Both widths are rounded to whole pixels, so text that fits a
    // fractional width exactly can read as one pixel over.
    const hasOverflow = element.scrollWidth - element.clientWidth > 1;

    setIsTruncated(hasOverflow);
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

    return function disconnectObserver() {
      observer.disconnect();
    };
  }

  useEffect(() => {
    if (typeof value === "string") updateTruncation();
  }, [value]);

  useEffect(setupResizeListener, []);
  useEffect(setupObserver, []);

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

  const middle =
    overflow === "middle" && typeof value === "string"
      ? splitForMiddle(value)
      : null;

  const content = middle ? (
    <span
      data-slot="overflow-text"
      data-truncated={isTruncated}
      className="flex min-w-0 whitespace-nowrap"
    >
      {/* The name in one piece for screen readers and text queries; the
          pieces drawn beside it are only how it looks. */}
      <span className="sr-only">{value}</span>
      <span aria-hidden className="flex min-w-0">
        <span
          ref={elementRef}
          data-truncated={isTruncated}
          className="min-w-0 overflow-hidden data-[truncated=true]:mask-r-from-60%"
        >
          {renderLabel(middle.head)}
        </span>
        {isTruncated && <span className="shrink-0">{renderLabel("…")}</span>}
        <span className="shrink-0">{renderLabel(middle.tail)}</span>
      </span>
    </span>
  ) : (
    <span
      ref={elementRef}
      data-slot="overflow-text"
      data-truncated={isTruncated}
      className={cn(
        "block min-w-0 overflow-hidden whitespace-nowrap",
        overflow === "ellipsis" && "text-ellipsis",
        // Important: a parent that truncates its last child would bring the
        // ellipsis back.
        overflow === "fade" &&
          "!text-clip data-[truncated=true]:mask-r-from-80%",
      )}
    >
      {renderLabel(value)}
    </span>
  );

  if (isTruncated && tooltip) {
    return (
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger asChild>{content}</TooltipTrigger>
          <TooltipContent data-slot="overflow-text-tooltip">
            {typeof value === "string" ? (
              <p data-slot="overflow-text-tooltip-text">{value}</p>
            ) : (
              value
            )}
          </TooltipContent>
        </Tooltip>
      </TooltipProvider>
    );
  }

  return content;
}
