import React from "react";
import { LiveOnly } from "@/providers/known-pictures/known-pictures";
import { OutputMedia } from "../components/OutputMedia";
import { YouTubeEmbed } from "@/components/molecules/YouTubeEmbed/YouTubeEmbed";
import {
  getYouTubeVideoId,
  getYouTubeWatchUrl,
  isYouTubeUrl,
} from "@/components/molecules/YouTubeEmbed/helpers";
import {
  OutputRenderer,
  OutputMetadata,
  DownloadContent,
  CopyContent,
} from "../types";

const videoExtensions = [
  ".mp4",
  ".webm",
  ".ogg",
  ".mov",
  ".avi",
  ".mkv",
  ".m4v",
];

const videoMimeTypes = [
  "video/mp4",
  "video/webm",
  "video/ogg",
  "video/quicktime",
  "video/x-msvideo",
  "video/x-matroska",
];

function guessMimeType(url: string): string | null {
  if (url.startsWith("data:")) {
    const mimeMatch = url.match(/^data:([^;,]+)/);
    return mimeMatch?.[1] || null;
  }
  const extension = url.split(/[?#]/)[0].split(".").pop()?.toLowerCase();
  const mimeMap: Record<string, string> = {
    mp4: "video/mp4",
    webm: "video/webm",
    ogg: "video/ogg",
    mov: "video/quicktime",
    avi: "video/x-msvideo",
    mkv: "video/x-matroska",
    m4v: "video/mp4",
  };
  return extension ? mimeMap[extension] || null : null;
}

const VIMEO_REGEX = /^https?:\/\/(?:www\.)?vimeo\.com\/(\d+)/;

function isYouTubeVideoURL(url: string): boolean {
  return /^https?:\/\//i.test(url) && getYouTubeVideoId(url) !== null;
}

function getVimeoVideoID(url: string): string | null {
  const match = url.match(VIMEO_REGEX);
  return match ? match[1] : null;
}

function isEmbeddableVideoURL(url: string): boolean {
  return isYouTubeVideoURL(url) || getVimeoVideoID(url) !== null;
}

function canRenderVideo(value: unknown, metadata?: OutputMetadata): boolean {
  if (typeof value !== "string") return false;

  if (
    metadata?.type === "video" ||
    (metadata?.mimeType && videoMimeTypes.includes(metadata.mimeType))
  ) {
    return true;
  }

  if (value.startsWith("data:video/")) {
    return true;
  }

  if (isEmbeddableVideoURL(value)) {
    return true;
  }

  if (value.startsWith("http://") || value.startsWith("https://")) {
    const cleanURL = value.split(/[?#]/)[0].toLowerCase();
    if (videoExtensions.some((ext) => cleanURL.endsWith(ext))) {
      return true;
    }
  }

  if (metadata?.filename) {
    return videoExtensions.some((ext) =>
      metadata.filename!.toLowerCase().endsWith(ext),
    );
  }

  return false;
}

function renderVideo(
  value: unknown,
  metadata?: OutputMetadata,
): React.ReactNode {
  const videoUrl = String(value);

  if (isYouTubeVideoURL(videoUrl)) {
    return (
      <LiveOnly instead={renderVideoLink(videoUrl)}>
        <div className="group relative aspect-video w-full">
          <YouTubeEmbed
            url={videoUrl}
            className="rounded-md border border-border-base"
          />
        </div>
      </LiveOnly>
    );
  }

  // Video metadata can bring any other YouTube page here. It stays a link,
  // like in markdown: a <video> would fetch it before consent.
  if (isYouTubeUrl(videoUrl)) return renderVideoLink(videoUrl);

  const vimeoID = getVimeoVideoID(videoUrl);
  if (vimeoID) {
    return (
      <LiveOnly instead={renderVideoLink(videoUrl)}>
        <div className="group relative aspect-video w-full">
          <iframe
            className="h-full w-full rounded-md border border-border-base"
            src={`https://player.vimeo.com/video/${vimeoID}`}
            allow="autoplay; fullscreen; picture-in-picture"
            allowFullScreen
            sandbox="allow-scripts allow-same-origin allow-presentation allow-fullscreen allow-popups"
            title="Vimeo video"
          />
        </div>
      </LiveOnly>
    );
  }

  return (
    <OutputMedia src={videoUrl} kind="video" label={metadata?.filename}>
      <div className="group relative">
        <video
          controls
          className="h-auto max-w-full rounded-md border border-border-base"
          preload="metadata"
        >
          <source src={videoUrl} type={metadata?.mimeType || "video/mp4"} />
          Your browser does not support the video tag.
        </video>
      </div>
    </OutputMedia>
  );
}

function renderVideoLink(url: string) {
  return (
    <a
      href={isYouTubeUrl(url) ? (getYouTubeWatchUrl(url) ?? undefined) : url}
      target="_blank"
      rel="noopener noreferrer"
      className="text-info-foreground underline"
    >
      {url}
    </a>
  );
}

function getCopyContentVideo(
  value: unknown,
  metadata?: OutputMetadata,
): CopyContent | null {
  const videoUrl = String(value);

  // For embeddable URLs, just copy the URL text
  if (isEmbeddableVideoURL(videoUrl)) {
    return {
      mimeType: "text/plain",
      data: videoUrl,
      fallbackText: videoUrl,
    };
  }

  if (videoUrl.startsWith("data:")) {
    const mimeMatch = videoUrl.match(/data:([^;]+)/);
    const mimeType = mimeMatch?.[1] || "video/mp4";

    return {
      mimeType: mimeType,
      data: videoUrl,
      alternativeMimeTypes: ["text/plain"],
      fallbackText: videoUrl,
    };
  }

  const mimeType = metadata?.mimeType || guessMimeType(videoUrl) || "video/mp4";

  return {
    mimeType: mimeType,
    data: async () => {
      const response = await fetch(videoUrl);
      return await response.blob();
    },
    alternativeMimeTypes: ["text/plain"],
    fallbackText: videoUrl,
  };
}

function getDownloadContentVideo(
  value: unknown,
  metadata?: OutputMetadata,
): DownloadContent | null {
  const videoUrl = String(value);

  if (isEmbeddableVideoURL(videoUrl)) {
    return {
      data: new Blob([videoUrl], { type: "text/plain" }),
      filename: metadata?.filename || "video-url.txt",
      mimeType: "text/plain",
    };
  }

  if (videoUrl.startsWith("data:")) {
    const [mimeInfo, base64Data] = videoUrl.split(",");
    const mimeType = mimeInfo.match(/data:([^;]+)/)?.[1] || "video/mp4";
    const byteCharacters = atob(base64Data);
    const byteNumbers = new Array(byteCharacters.length);

    for (let i = 0; i < byteCharacters.length; i++) {
      byteNumbers[i] = byteCharacters.charCodeAt(i);
    }

    const byteArray = new Uint8Array(byteNumbers);
    const blob = new Blob([byteArray], { type: mimeType });

    const extension = mimeType.split("/")[1] || "mp4";
    return {
      data: blob,
      filename: metadata?.filename || `video.${extension}`,
      mimeType,
    };
  }

  return {
    data: videoUrl,
    filename: metadata?.filename || "video.mp4",
    mimeType: metadata?.mimeType || "video/mp4",
  };
}

function isConcatenableVideo(
  _value: unknown,
  _metadata?: OutputMetadata,
): boolean {
  return false;
}

export const videoRenderer: OutputRenderer = {
  name: "VideoRenderer",
  priority: 45,
  canRender: canRenderVideo,
  render: renderVideo,
  getCopyContent: getCopyContentVideo,
  getDownloadContent: getDownloadContentVideo,
  isConcatenable: isConcatenableVideo,
};
