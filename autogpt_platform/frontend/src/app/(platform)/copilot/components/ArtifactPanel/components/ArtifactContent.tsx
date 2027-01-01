"use client";

import { Text } from "@/components/atoms/Text/Text";
import { globalRegistry } from "@/components/contextual/OutputRenderers";
import { codeRenderer } from "@/components/contextual/OutputRenderers/renderers/CodeRenderer";
import { SandboxedHtmlFrame } from "@/components/contextual/SandboxedHtmlFrame/SandboxedHtmlFrame";
import { LiveContentContext } from "@/providers/known-pictures/known-pictures";
import { Suspense, useContext, useState } from "react";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import type { ArtifactRef } from "../../../store";
import type { ArtifactClassification } from "../helpers";
import { ArtifactErrorBoundary } from "./ArtifactErrorBoundary";
import { ArtifactNoPreview } from "./ArtifactNoPreview";
import { ArtifactReactPreview } from "./ArtifactReactPreview";
import { ArtifactSkeleton } from "./ArtifactSkeleton";
import { ExpertArtifactContent } from "./ExpertArtifactContent";
import {
  FRAGMENT_LINK_INTERCEPTOR_SCRIPT,
  TAILWIND_CDN_URL,
  wrapWithHeadInjection,
} from "@/lib/iframe-sandbox-csp";
import {
  artifactContentCacheKey,
  useArtifactContent,
} from "./useArtifactContent";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";

interface Props {
  artifact: ArtifactRef;
  isSourceView: boolean;
  classification: ArtifactClassification;
}

function ArtifactContentLoader({
  artifact,
  isSourceView,
  classification,
}: Props) {
  const { content, pdfUrl, mediaUrl, isLoading, error, scrollRef, retry } =
    useArtifactContent(artifact, classification);

  if (isLoading) {
    return <ArtifactSkeleton extraLine />;
  }

  if (error) {
    return (
      <div
        role="alert"
        className="flex flex-col items-center justify-center gap-3 p-8 text-center"
      >
        <Text variant="body" leading="5" as="p" tone="muted">
          Failed to load content
        </Text>
        <Text variant="small" leading="4" as="p" tone="subtle">
          {error}
        </Text>
        <button
          type="button"
          onClick={retry}
          className="rounded-md border border-border-base bg-surface px-3 py-1.5 shadow-sm transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-brand/60 focus-visible:outline-none"
        >
          <Text
            as="span"
            variant="small"
            weight="medium"
            leading="4"
            tone="body"
            className="block"
          >
            Try again
          </Text>
        </button>
      </div>
    );
  }

  return (
    <div ref={scrollRef} className="flex-1 overflow-y-auto">
      <ArtifactErrorBoundary
        artifactID={artifact.id}
        artifactTitle={artifact.title}
        artifactType={classification.type}
        content={content}
      >
        <ArtifactRenderer
          artifact={artifact}
          content={content}
          pdfUrl={pdfUrl}
          mediaUrl={mediaUrl}
          isSourceView={isSourceView}
          classification={classification}
        />
      </ArtifactErrorBoundary>
    </div>
  );
}

function withCacheBust(src: string, nonce: number): string {
  if (nonce === 0) return src;
  const sep = src.includes("?") ? "&" : "?";
  return `${src}${sep}_retry=${nonce}`;
}

function ArtifactImage({ src, alt }: { src: string; alt: string }) {
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState(false);
  // Incremented on every Try Again so the URL changes and the browser
  // can't reuse a negative-cached response (SECRT-2221).
  const [retryNonce, setRetryNonce] = useState(0);

  if (error) {
    return (
      <div
        role="alert"
        className="flex flex-col items-center justify-center gap-3 p-8 text-center"
      >
        <Text variant="body" leading="5" as="p" tone="muted">
          Failed to load image
        </Text>
        <button
          type="button"
          onClick={() => {
            setError(false);
            setLoaded(false);
            setRetryNonce((n) => n + 1);
          }}
          className="rounded-md border border-border-base bg-surface px-3 py-1.5 shadow-sm transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-brand/60 focus-visible:outline-none"
        >
          <Text
            as="span"
            variant="small"
            weight="medium"
            leading="4"
            tone="body"
            className="block"
          >
            Try again
          </Text>
        </button>
      </div>
    );
  }

  return (
    <div className="relative flex items-center justify-center p-4">
      {!loaded && (
        <Skeleton
          variant="translucent"
          className="absolute inset-4 h-[calc(100%-2rem)] w-[calc(100%-2rem)] rounded-md"
        />
      )}
      {/* eslint-disable-next-line @next/next/no-img-element -- an artifact URL with a cache-busting query, not an optimisable static asset */}
      <img
        src={withCacheBust(src, retryNonce)}
        alt={alt}
        className={`max-h-full max-w-full object-contain transition-opacity ${loaded ? "opacity-100" : "opacity-0"}`}
        onLoad={() => setLoaded(true)}
        onError={() => setError(true)}
      />
    </div>
  );
}

function ArtifactVideo({ src }: { src: string }) {
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState(false);
  const [retryNonce, setRetryNonce] = useState(0);

  if (error) {
    return (
      <div
        role="alert"
        className="flex flex-col items-center justify-center gap-3 p-8 text-center"
      >
        <Text variant="body" leading="5" as="p" tone="muted">
          Failed to load video
        </Text>
        <button
          type="button"
          onClick={() => {
            setError(false);
            setLoaded(false);
            setRetryNonce((n) => n + 1);
          }}
          className="rounded-md border border-border-base bg-surface px-3 py-1.5 shadow-sm transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-brand/60 focus-visible:outline-none"
        >
          <Text
            as="span"
            variant="small"
            weight="medium"
            leading="4"
            tone="body"
            className="block"
          >
            Try again
          </Text>
        </button>
      </div>
    );
  }

  return (
    <div className="relative flex items-center justify-center p-4">
      {!loaded && (
        <Skeleton
          variant="translucent"
          className="absolute inset-4 h-[calc(100%-2rem)] w-[calc(100%-2rem)] rounded-md"
        />
      )}
      <video
        src={withCacheBust(src, retryNonce)}
        controls
        preload="metadata"
        className={`max-h-full max-w-full rounded-md transition-opacity ${loaded ? "opacity-100" : "opacity-0"}`}
        onLoadedMetadata={() => setLoaded(true)}
        onError={() => setError(true)}
      />
    </div>
  );
}

function ArtifactRenderer({
  artifact,
  content,
  pdfUrl,
  mediaUrl,
  isSourceView,
  classification,
}: {
  artifact: ArtifactRef;
  content: string | null;
  pdfUrl: string | null;
  mediaUrl: string | null;
  isSourceView: boolean;
  classification: ArtifactClassification;
}) {
  const isLive = useContext(LiveContentContext);

  // Image: render directly from URL (no content fetch)
  if (classification.type === "image") {
    return (
      <ArtifactImage
        key={artifact.sourceUrl}
        src={mediaUrl ?? artifact.sourceUrl}
        alt={artifact.title}
      />
    );
  }

  // Video: render with <video> controls (no content fetch)
  if (classification.type === "video") {
    return (
      <ArtifactVideo
        key={artifact.sourceUrl}
        src={mediaUrl ?? artifact.sourceUrl}
      />
    );
  }

  if (classification.type === "pdf" && pdfUrl) {
    // Chromium does not render PDFs in sandboxed iframes. The fetch hook
    // validates the response before creating this unsandboxed blob URL.
    return (
      <iframe src={pdfUrl} className="h-full w-full" title={artifact.title} />
    );
  }

  if (content === null) return null;

  const isPage = ["html", "react"].includes(classification.type);

  // Source view: always show raw text
  if (isSourceView || (isPage && !isLive)) {
    return (
      <div className="p-4">
        <Text
          variant="body"
          mono
          leading="5"
          as="pre"
          tone="emphasis"
          className="break-words whitespace-pre-wrap"
        >
          {content}
        </Text>
      </div>
    );
  }

  if (classification.type === "html") {
    // Inject Tailwind CDN — no CSP (see iframe-sandbox-csp.ts for why)
    const tailwindScript = `<script src="${TAILWIND_CDN_URL}"></script>`;
    const wrapped = wrapWithHeadInjection(
      content,
      tailwindScript + FRAGMENT_LINK_INTERCEPTOR_SCRIPT,
    );
    return (
      <SandboxedHtmlFrame
        html={wrapped}
        className="h-full w-full border-0"
        title={artifact.title}
      />
    );
  }

  if (classification.type === "react") {
    return <ArtifactReactPreview source={content} title={artifact.title} />;
  }

  // Code: pass with explicit type metadata so CodeRenderer matches
  // (prevents higher-priority MarkdownRenderer from claiming it)
  if (classification.type === "code") {
    const ext = artifact.title.split(".").pop() ?? "";
    const codeMeta = {
      mimeType: artifact.mimeType ?? undefined,
      filename: artifact.title,
      type: "code",
      language: ext,
    };
    return <div className="p-4">{codeRenderer.render(content, codeMeta)}</div>;
  }

  // JSON: parse first so the JSONRenderer gets an object, not a string
  // (prevents higher-priority MarkdownRenderer from claiming it)
  if (classification.type === "json") {
    try {
      const parsed = JSON.parse(content);
      const jsonMeta = {
        mimeType: "application/json",
        type: "json",
        filename: artifact.title,
      };
      const jsonRenderer = globalRegistry.getRenderer(parsed, jsonMeta);
      if (jsonRenderer) {
        return (
          <div className="p-4">{jsonRenderer.render(parsed, jsonMeta)}</div>
        );
      }
    } catch {
      // invalid JSON — fall through to plain text
    }
  }

  // CSV: pass with explicit metadata so CSVRenderer matches
  if (classification.type === "csv") {
    const normalizedMime = artifact.mimeType
      ?.toLowerCase()
      .split(";")[0]
      ?.trim();
    const csvMimeType =
      normalizedMime === "text/tab-separated-values" ||
      artifact.title.toLowerCase().endsWith(".tsv")
        ? "text/tab-separated-values"
        : "text/csv";
    const csvMeta = { mimeType: csvMimeType, filename: artifact.title };
    const csvRenderer = globalRegistry.getRenderer(content, csvMeta);
    if (csvRenderer) {
      return <div className="p-4">{csvRenderer.render(content, csvMeta)}</div>;
    }
  }

  // Try the global renderer registry
  const metadata = {
    mimeType: artifact.mimeType ?? undefined,
    filename: artifact.title,
  };
  const renderer = globalRegistry.getRenderer(content, metadata);
  if (renderer) {
    return <div className="p-4">{renderer.render(content, metadata)}</div>;
  }

  // Fallback: plain text
  return (
    <div className="p-4">
      <Text
        variant="body"
        mono
        leading="5"
        as="pre"
        tone="emphasis"
        className="break-words whitespace-pre-wrap"
      >
        {content}
      </Text>
    </div>
  );
}

export function ArtifactContent(props: Props) {
  const ownerId = useAuthStore((state) => state.user?.id);
  if (props.artifact.expert) {
    return <ExpertArtifactContent expert={props.artifact.expert} />;
  }
  // Whatever opened it, a file with no preview never has its bytes shown as text.
  if (!props.classification.openable) {
    return <ArtifactNoPreview artifact={props.artifact} />;
  }
  return (
    <Suspense fallback={<ArtifactSkeleton />}>
      <ArtifactContentLoader
        key={artifactContentCacheKey(
          {
            ...props.artifact,
            id: props.artifact.documentId ?? props.artifact.id,
          },
          ownerId,
        )}
        {...props}
      />
    </Suspense>
  );
}
