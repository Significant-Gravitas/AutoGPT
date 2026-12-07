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
  /** How cut-off text ends: with an ellipsis, or fading out at the edge. */
  overflow?: "ellipsis" | "fade";
  /** False when the caller shows the full value some other way. */
  tooltip?: boolean;
  /** Take the size, weight and colour of the text around it. */
  inherit?: boolean;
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

    const hasOverflow = element.scrollWidth > element.clientWidth;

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

  const content = (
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
      {inherit ? (
        <span data-slot="overflow-text-label" className={className}>
          {value}
        </span>
      ) : (
        <Text
          data-slot="overflow-text-label"
          variant={variant}
          as="span"
          className={className}
          {...restProps}
        >
          {value}
        </Text>
      )}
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
