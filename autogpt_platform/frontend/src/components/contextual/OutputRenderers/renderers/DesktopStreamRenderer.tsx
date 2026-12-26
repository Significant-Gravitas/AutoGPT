import React, { useEffect, useRef, useState } from "react";
import {
  ArrowExpandIcon,
  ArrowUpRight01Icon,
  ComputerIcon,
} from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  OutputRenderer,
  OutputMetadata,
  DownloadContent,
  CopyContent,
} from "../types";
import { useDesktopStreamLiveness } from "./useDesktopStreamLiveness";

export interface DesktopStreamValue {
  kind: "desktop_stream";
  url: string;
  provider: string;
  sandbox_id: string;
  requires_auth?: boolean;
}

const DESKTOP_PREVIEW_PATH = "/api/proxy/api/desktop-preview";

function isStreamUrl(url: unknown): url is string {
  if (typeof url !== "string") return false;
  // The frame runs allow-scripts allow-same-origin, so on our own origin it may
  // load only the desktop-preview route, and anywhere else only https.
  if (url.startsWith("/") && !url.startsWith("//")) return isPreviewLink(url);
  try {
    const parsed = new URL(url);
    return (
      parsed.protocol === "https:" &&
      parsed.origin !== globalThis.location?.origin
    );
  } catch {
    return false;
  }
}

function isPreviewLink(url: string): boolean {
  if (!url.startsWith("/") || url.startsWith("//")) return false;
  return (
    new URL(url, "https://origin.invalid").pathname === DESKTOP_PREVIEW_PATH
  );
}

export function isDesktopStream(value: unknown): value is DesktopStreamValue {
  if (typeof value !== "object" || value === null) return false;
  const candidate = value as Record<string, unknown>;
  // This renderer is in the global registry, so any output shaped like a
  // stream reaches the iframe; only a URL that can resolve to our own origin
  // or to an https host may.
  return (
    candidate.kind === "desktop_stream" &&
    isStreamUrl(candidate.url) &&
    typeof candidate.sandbox_id === "string"
  );
}

interface PreviewProps {
  value: DesktopStreamValue;
  /** False on a shared transcript: the owner-bound link would only answer
   *  the viewer with a 404, so the frame is replaced by a notice. */
  ownerView?: boolean;
  /** `body-md` inside a profile tab, whose copy reads at 15px. */
  textSize?: "body" | "body-md";
  /** Offered once the stream has stopped; opens the desktop again. */
  onReconnect?: () => void;
  reconnecting?: boolean;
}

export function DesktopStreamPreview({
  value,
  ownerView = true,
  textSize = "body",
  onReconnect,
  reconnecting = false,
}: PreviewProps) {
  const frameRef = useRef<HTMLIFrameElement>(null);
  const ownerOnly = value.requires_auth === true && !ownerView;
  const liveness = useDesktopStreamLiveness(
    value.url,
    !ownerOnly && value.requires_auth === true && isPreviewLink(value.url),
  );
  const ended = liveness === "ended";
  const [canFullscreen, setCanFullscreen] = useState(false);

  useEffect(() => {
    setCanFullscreen(!!document.fullscreenEnabled);
  }, []);

  async function handleFullscreen() {
    const frame = frameRef.current;
    if (!frame || typeof frame.requestFullscreen !== "function") return;
    try {
      await frame.requestFullscreen();
    } catch {
      // A denied request leaves the frame inline; nothing else to do.
    }
  }

  return (
    <div className="overflow-hidden rounded-lg border border-border-base">
      <div className="flex items-center justify-between border-b border-border-base bg-surface-muted px-3 py-2">
        {/* The colour on the bar and the buttons is the icons' currentColor. */}
        <div className="flex items-center gap-2 text-foreground-body">
          <Icon icon={ComputerIcon} size={16} />
          <Text
            variant={textSize === "body-md" ? "body-md" : "body"}
            weight="medium"
            leading={textSize === "body-md" ? undefined : "5"}
            as="span"
            tone="body"
          >
            Interactive Desktop
          </Text>
          <span className="flex rounded bg-surface-active px-1.5 py-0.5">
            <Text
              variant="small"
              transform="uppercase"
              leading="4"
              as="span"
              tone="secondary"
            >
              {value.provider}
            </Text>
          </span>
        </div>
        {!ownerOnly && !ended && (
          <div className="flex items-center gap-2">
            {canFullscreen && (
              <button
                type="button"
                onClick={handleFullscreen}
                className="flex items-center gap-1 rounded px-2 py-1 text-foreground-secondary hover:bg-surface-active"
                aria-label="Fullscreen"
              >
                <Icon icon={ArrowExpandIcon} size={14} />
                <Text variant="small" leading="4" as="span" tone="secondary">
                  Fullscreen
                </Text>
              </button>
            )}
            <a
              href={value.url}
              target="_blank"
              rel="noopener noreferrer"
              className="flex items-center gap-1 rounded px-2 py-1 text-foreground-secondary hover:bg-surface-active"
            >
              <Icon icon={ArrowUpRight01Icon} size={14} />
              <Text variant="small" leading="4" as="span" tone="secondary">
                Open in new tab
              </Text>
            </a>
          </div>
        )}
      </div>
      {ownerOnly ? (
        <FrameNotice textSize={textSize}>
          The live desktop is only visible to the owner of this chat.
        </FrameNotice>
      ) : ended ? (
        <FrameNotice
          textSize={textSize}
          action={
            onReconnect && (
              <Button
                variant="secondary"
                size="small"
                loading={reconnecting}
                onClick={onReconnect}
              >
                Reconnect
              </Button>
            )
          }
        >
          This live desktop has stopped.
        </FrameNotice>
      ) : liveness === "checking" ? (
        <div className="aspect-video w-full bg-surface-inverse-hover" />
      ) : (
        <iframe
          ref={frameRef}
          src={value.url}
          sandbox="allow-scripts allow-same-origin allow-popups"
          allow="clipboard-read; clipboard-write; fullscreen"
          className="aspect-video w-full bg-surface-inverse-hover"
          title={`Interactive desktop (${value.sandbox_id})`}
        />
      )}
      <div className="border-t border-border-base bg-surface-muted px-3 py-2">
        <Text variant="small" weight="medium" leading="4" tone="body">
          {value.requires_auth
            ? "Only the owner of this chat can view the live desktop. "
            : ""}
          The AI works on this desktop with full access, so anything signed in
          here is visible to it. Do not sign into personal accounts.
        </Text>
      </div>
    </div>
  );
}

interface FrameNoticeProps {
  textSize: "body" | "body-md";
  children: React.ReactNode;
  action?: React.ReactNode;
}

function FrameNotice({ textSize, children, action }: FrameNoticeProps) {
  return (
    <div
      role="status"
      className="flex aspect-video w-full flex-col items-center justify-center gap-3 bg-surface-inverse-hover px-6"
    >
      <Text
        variant={textSize === "body-md" ? "body-md" : "body"}
        leading={textSize === "body-md" ? undefined : "5"}
        tone="subtle"
        className="text-center"
      >
        {children}
      </Text>
      {action}
    </div>
  );
}

function canRenderDesktopStream(
  value: unknown,
  _metadata?: OutputMetadata,
): boolean {
  return isDesktopStream(value);
}

function renderDesktopStream(
  value: unknown,
  _metadata?: OutputMetadata,
): React.ReactNode {
  if (!isDesktopStream(value)) return null;
  return <DesktopStreamPreview value={value} />;
}

function getCopyContentDesktopStream(
  value: unknown,
  _metadata?: OutputMetadata,
): CopyContent | null {
  if (!isDesktopStream(value)) return null;
  return {
    mimeType: "text/plain",
    data: value.url,
    fallbackText: value.url,
  };
}

function getDownloadContentDesktopStream(
  _value: unknown,
  _metadata?: OutputMetadata,
): DownloadContent | null {
  return null;
}

export const desktopStreamRenderer: OutputRenderer = {
  name: "DesktopStreamRenderer",
  priority: 80,
  canRender: canRenderDesktopStream,
  render: renderDesktopStream,
  getCopyContent: getCopyContentDesktopStream,
  getDownloadContent: getDownloadContentDesktopStream,
  isConcatenable: () => false,
};
