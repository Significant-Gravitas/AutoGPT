"use client";

import { lazyComponent } from "@/lib/lazy-component";
import { looksLikeMarkdown } from "@/lib/markdown-detection";
import React from "react";
import {
  OutputRenderer,
  OutputMetadata,
  DownloadContent,
  CopyContent,
} from "../types";

// The markdown, math and highlighting libraries load when an output first
// shows; until they are here the output shows as plain text.
const markdownContent = lazyComponent(() =>
  import("./MarkdownContent").then((module) => module.MarkdownContent),
);

export const preloadMarkdownContent = markdownContent.preload;
const MarkdownContent = markdownContent.Loaded;

function canRenderMarkdown(value: unknown, metadata?: OutputMetadata): boolean {
  if (
    metadata?.type === "markdown" ||
    metadata?.mimeType === "text/markdown" ||
    metadata?.mimeType === "text/x-markdown"
  ) {
    return true;
  }

  if (typeof value !== "string") {
    return false;
  }

  if (metadata?.filename?.toLowerCase().endsWith(".md")) {
    return true;
  }

  return looksLikeMarkdown(value);
}

function renderMarkdown(
  value: unknown,
  _metadata?: OutputMetadata,
): React.ReactNode {
  return <MarkdownOutput value={String(value)} />;
}

function MarkdownOutput({ value }: { value: string }) {
  if (!markdownContent.useIsLoaded()) {
    return (
      <div className="markdown-output break-words whitespace-pre-wrap">
        {value}
      </div>
    );
  }
  return <MarkdownContent value={value} />;
}

function getCopyContentMarkdown(
  value: unknown,
  _metadata?: OutputMetadata,
): CopyContent | null {
  const markdownText = String(value);
  return {
    mimeType: "text/markdown",
    data: markdownText,
    fallbackText: markdownText,
    alternativeMimeTypes: ["text/plain"],
  };
}

function getDownloadContentMarkdown(
  value: unknown,
  metadata?: OutputMetadata,
): DownloadContent | null {
  const markdownText = String(value);
  const blob = new Blob([markdownText], { type: "text/markdown" });

  return {
    data: blob,
    filename: metadata?.filename || "output.md",
    mimeType: "text/markdown",
  };
}

function isConcatenableMarkdown(
  _value: unknown,
  _metadata?: OutputMetadata,
): boolean {
  return true;
}

export const markdownRenderer: OutputRenderer = {
  name: "MarkdownRenderer",
  priority: 35,
  canRender: canRenderMarkdown,
  render: renderMarkdown,
  getCopyContent: getCopyContentMarkdown,
  getDownloadContent: getDownloadContentMarkdown,
  isConcatenable: isConcatenableMarkdown,
};
