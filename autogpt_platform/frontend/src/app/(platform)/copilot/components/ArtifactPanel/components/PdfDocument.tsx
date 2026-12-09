"use client";

import { useEffect, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  "pdfjs-dist/build/pdf.worker.min.mjs",
  import.meta.url,
).toString();

/** Room kept around the pages so their edges never touch the stage's. */
const STAGE_PADDING = 16;
const MAX_FIT_SCALE = 1.5;

export interface PdfMetrics {
  pageCount: number;
  /** The scale a page is drawn at until the reader zooms. */
  fitScale: number;
}

interface Props {
  url: string;
  /** The scale to draw at, or null to fit the pages to the stage's width. */
  zoom?: number | null;
  onMetrics?: (metrics: PdfMetrics | null) => void;
}

/** A PDF as pages on a stage, drawn by pdf.js so it looks the same in every
 *  browser: fitted to the width until the reader zooms, then scrolling both
 *  ways. */
export function PdfDocument({ url, zoom = null, onMetrics }: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [stageWidth, setStageWidth] = useState(0);
  const [pageCount, setPageCount] = useState(0);
  // The first page's width at scale 1; the rest are taken to match it.
  const [pageWidth, setPageWidth] = useState(0);

  useEffect(() => {
    const node = stageRef.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    function measure() {
      if (node) setStageWidth(node.clientWidth - STAGE_PADDING);
    }
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  // As wide as the stage, but no larger than reads well: on a wide stage a
  // page blown up to the full width shows a few lines at a time.
  const fitScale =
    pageWidth && stageWidth > 0
      ? Math.min(MAX_FIT_SCALE, stageWidth / pageWidth)
      : 1;
  useEffect(() => {
    onMetrics?.(pageCount ? { pageCount, fitScale } : null);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- onMetrics is the parent's setter
  }, [pageCount, fitScale]);

  const width = pageWidth ? pageWidth * (zoom ?? fitScale) : undefined;

  return (
    <div
      ref={stageRef}
      className="scrollbar-thin h-full scrollbar-thumb-surface-active scrollbar-track-transparent overflow-auto bg-surface-hover"
    >
      <Document
        file={url}
        onLoadSuccess={async (pdf) => {
          const first = await pdf.getPage(1);
          setPageWidth(first.getViewport({ scale: 1 }).width);
          setPageCount(pdf.numPages);
        }}
        loading={
          <Skeleton variant="translucent" className="m-2 h-96 rounded-lg" />
        }
        error={
          <Text
            variant="body"
            tone="muted"
            role="alert"
            className="p-8 text-center"
          >
            Couldn&apos;t open this PDF. Download it to read it.
          </Text>
        }
        // Grows with the pages so zoomed ones scroll from their true edges,
        // and centres ones narrower than the stage.
        className="flex w-max min-w-full flex-col items-center gap-2 p-2"
      >
        {width !== undefined &&
          Array.from({ length: pageCount }, (_, index) => (
            <Page
              key={index}
              pageNumber={index + 1}
              width={width}
              loading={null}
              className="overflow-hidden rounded-lg border border-border-base bg-surface shadow-sm"
            />
          ))}
      </Document>
    </div>
  );
}
