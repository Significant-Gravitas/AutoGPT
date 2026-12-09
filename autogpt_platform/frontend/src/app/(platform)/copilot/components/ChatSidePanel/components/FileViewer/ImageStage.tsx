"use client";

import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { fitScaleFor, type ImageMetrics } from "./helpers";

/** Room kept around the image so its edges never touch the stage's. */
const STAGE_PADDING = 16;

interface Props {
  src: string;
  alt: string;
  /** The scale to draw at, or null to fit the stage. */
  zoom: number | null;
  onMetrics: (metrics: ImageMetrics | null) => void;
}

/** An image on a stage: fitted to it until the reader zooms, then at the
 *  chosen scale with the stage scrolling to pan. */
export function ImageStage({ src, alt, zoom, onMetrics }: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [stage, setStage] = useState({ w: 0, h: 0 });
  const [failed, setFailed] = useState(false);
  // Changes the URL on every retry, so a cached failure is not served again.
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const node = stageRef.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    function measure() {
      if (!node) return;
      setStage({
        w: node.clientWidth - STAGE_PADDING,
        h: node.clientHeight - STAGE_PADDING,
      });
    }
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const fitScale = natural
    ? fitScaleFor(natural.w, natural.h, stage.w, stage.h)
    : 1;
  const naturalWidth = natural?.w ?? 0;
  const naturalHeight = natural?.h ?? 0;
  useEffect(() => {
    onMetrics(naturalWidth ? { naturalWidth, naturalHeight, fitScale } : null);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- onMetrics is the parent's setter
  }, [naturalWidth, naturalHeight, fitScale]);

  if (failed) {
    return (
      <div
        role="alert"
        className="flex min-h-0 flex-1 flex-col items-center justify-center gap-3 bg-surface-hover p-8 text-center"
      >
        <Text variant="body" tone="muted">
          Couldn&apos;t load this image.
        </Text>
        <Button
          variant="outline"
          size="small"
          onClick={() => {
            setFailed(false);
            setNatural(null);
            setRetry(retry + 1);
          }}
        >
          Try again
        </Button>
      </div>
    );
  }

  const scale = zoom ?? fitScale;
  const separator = src.includes("?") ? "&" : "?";

  return (
    <div
      ref={stageRef}
      className="relative scrollbar-thin min-h-0 flex-1 scrollbar-thumb-surface-active scrollbar-track-transparent overflow-auto bg-surface-hover"
    >
      {!natural && (
        <Skeleton
          variant="translucent"
          className="absolute inset-2 h-auto w-auto rounded-lg"
        />
      )}
      {/* Grows with the image so a zoomed one scrolls from its true edges,
          and centres one smaller than the stage. */}
      <div className="flex min-h-full w-max min-w-full items-center justify-center p-2">
        {/* eslint-disable-next-line @next/next/no-img-element -- a workspace file behind the proxy, not an optimisable static asset */}
        <img
          src={retry ? `${src}${separator}_retry=${retry}` : src}
          alt={alt}
          draggable={false}
          style={
            natural
              ? { width: natural.w * scale, height: natural.h * scale }
              : undefined
          }
          className={cn(
            "max-w-none rounded-lg border border-border-base bg-surface shadow-sm transition-opacity duration-fast ease-out",
            natural ? "opacity-100" : "opacity-0",
          )}
          onLoad={(event) =>
            setNatural({
              w: event.currentTarget.naturalWidth,
              h: event.currentTarget.naturalHeight,
            })
          }
          onError={() => setFailed(true)}
        />
      </div>
    </div>
  );
}
