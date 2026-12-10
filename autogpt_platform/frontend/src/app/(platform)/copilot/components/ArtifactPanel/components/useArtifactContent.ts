"use client";

import { useEffect, useRef, useState } from "react";
import type { ArtifactRef } from "../../../store";
import type { ArtifactClassification } from "../helpers";
import { decodeArtifactText } from "./decodeArtifactText";
import { validatePDFBlob } from "./validatePDFBlob";

// Cap on cached text artifacts. Long sessions with many large artifacts
// would otherwise hold every opened one in memory.
const CONTENT_CACHE_MAX = 12;
const CONTENT_FETCH_MAX_RETRIES = 2;
const CONTENT_FETCH_RETRY_DELAY_MS = 500;

// Module-level LRU keyed by artifact id so a sibling action (e.g. Copy
// in ArtifactPanelHeader) can read what the panel already fetched without
// re-hitting the network.
const contentCache = new Map<string, string>();

class ArtifactFetchError extends Error {}

function isTransientArtifactFetchStatus(status: number): boolean {
  return status === 408 || status === 429 || status >= 500;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function getArtifactErrorMessage(body: unknown): string | null {
  if (typeof body === "string") {
    const trimmed = body.replace(/\s+/g, " ").trim();
    return trimmed || null;
  }

  if (!body || typeof body !== "object") return null;

  if (
    "detail" in body &&
    typeof body.detail === "string" &&
    body.detail.trim().length > 0
  ) {
    return body.detail.trim();
  }

  if (
    "error" in body &&
    typeof body.error === "string" &&
    body.error.trim().length > 0
  ) {
    return body.error.trim();
  }

  if (
    "detail" in body &&
    body.detail &&
    typeof body.detail === "object" &&
    "message" in body.detail &&
    typeof body.detail.message === "string" &&
    body.detail.message.trim().length > 0
  ) {
    return body.detail.message.trim();
  }

  return null;
}

async function parseArtifactFetchError(response: Response): Promise<string> {
  const prefix = `Failed to fetch: ${response.status}`;
  const contentType =
    response.headers?.get?.("content-type")?.toLowerCase() ?? "";

  try {
    if (
      contentType.includes("application/json") &&
      typeof response.json === "function"
    ) {
      const body = await response.json();
      const detail = getArtifactErrorMessage(body);
      return detail ? `${prefix} ${detail}` : prefix;
    }

    if (typeof response.text === "function") {
      const text = await response.text();
      const detail = getArtifactErrorMessage(text);
      return detail ? `${prefix} ${detail}` : prefix;
    }
  } catch {
    return prefix;
  }

  return prefix;
}

async function fetchArtifactResponse(url: string): Promise<Response> {
  for (let attempt = 0; attempt <= CONTENT_FETCH_MAX_RETRIES; attempt++) {
    try {
      const response = await fetch(url);
      if (response.ok) return response;

      if (
        !isTransientArtifactFetchStatus(response.status) ||
        attempt === CONTENT_FETCH_MAX_RETRIES
      ) {
        throw new ArtifactFetchError(await parseArtifactFetchError(response));
      }
    } catch (error) {
      if (error instanceof ArtifactFetchError) throw error;
      if (attempt === CONTENT_FETCH_MAX_RETRIES) {
        throw error instanceof Error
          ? error
          : new Error("Failed to fetch artifact");
      }
    }

    await sleep(CONTENT_FETCH_RETRY_DELAY_MS);
  }

  throw new Error("Failed to fetch artifact");
}

export async function readArtifactText(response: Response): Promise<string> {
  if (typeof response.arrayBuffer === "function") {
    return decodeArtifactText(await response.arrayBuffer());
  }
  return response.text();
}

export function getCachedArtifactContent(id: string): string | undefined {
  return contentCache.get(id);
}

export function forgetArtifactContent(id: string) {
  contentCache.delete(id);
}

export function clearContentCache() {
  contentCache.clear();
}

export function useArtifactContent(
  artifact: ArtifactRef,
  classification: ArtifactClassification,
) {
  const [content, setContent] = useState<string | null>(null);
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Bumped by `retry()` to force the fetch effect to re-run.
  const [retryNonce, setRetryNonce] = useState(0);
  const scrollPositions = useRef(new Map<string, number>());
  const scrollRef = useRef<HTMLDivElement>(null);
  // The document whose text is on screen. When Otto overwrites it, that text
  // stays up until the new text lands, so the page keeps its scroll position
  // instead of dropping to a skeleton.
  const shownDocumentIdRef = useRef<string | null>(null);

  function retry() {
    // Drop any cached failure/content for this id so we actually re-fetch.
    contentCache.delete(artifact.id);
    // Flip into loading + clear error synchronously with the click so the
    // user always sees the skeleton (rather than the error UI re-flashing
    // instantly for same-error retries). See SECRT-2224.
    setIsLoading(true);
    setError(null);
    setRetryNonce((n) => n + 1);
  }

  // Save scroll position when switching artifacts. Only save when the
  // content div has actually been mounted with a nonzero scrollTop, so we
  // don't overwrite a previously-saved position with 0 from a skeleton render.
  useEffect(() => {
    return () => {
      const node = scrollRef.current;
      if (node && node.scrollTop > 0) {
        scrollPositions.current.set(artifact.id, node.scrollTop);
      }
    };
  }, [artifact.id]);

  // Restore scroll position — wait until isLoading flips to false, since
  // the scroll container is replaced by a Skeleton during loading and the
  // real content div would otherwise mount with scrollTop=0.
  useEffect(() => {
    if (isLoading) return;
    const saved = scrollPositions.current.get(artifact.id);
    if (saved != null && scrollRef.current) {
      scrollRef.current.scrollTop = saved;
    }
  }, [artifact.id, isLoading]);

  useEffect(() => {
    if (classification.type === "image" || classification.type === "video") {
      shownDocumentIdRef.current = null;
      setContent(null);
      setPdfUrl(null);
      setError(null);
      setIsLoading(false);
      return;
    }

    let cancelled = false;
    const replacesShownText =
      classification.type !== "pdf" &&
      artifact.documentId != null &&
      artifact.documentId === shownDocumentIdRef.current;
    setIsLoading(!replacesShownText);
    setError(null);

    if (classification.type === "pdf") {
      let objectUrl: string | null = null;
      shownDocumentIdRef.current = null;
      setContent(null);
      setPdfUrl(null);
      fetchArtifactResponse(artifact.sourceUrl)
        .then((res) => res.blob())
        .then(async (blob) => {
          const pdfBlob = await validatePDFBlob(blob);
          objectUrl = URL.createObjectURL(pdfBlob);
          if (cancelled) {
            URL.revokeObjectURL(objectUrl);
            objectUrl = null;
            return;
          }
          setPdfUrl(objectUrl);
          setIsLoading(false);
        })
        .catch((err) => {
          if (!cancelled) {
            setError(err.message);
            setIsLoading(false);
          }
        });
      return () => {
        cancelled = true;
        if (objectUrl) URL.revokeObjectURL(objectUrl);
      };
    }

    setPdfUrl(null);
    // LRU touch — re-insert so the most-recently-used entry sits at the
    // tail and the oldest entry falls off the head first.
    const cache = contentCache;
    const cached = cache.get(artifact.id);
    if (cached !== undefined) {
      cache.delete(artifact.id);
      cache.set(artifact.id, cached);
      shownDocumentIdRef.current = artifact.documentId ?? artifact.id;
      setContent(cached);
      setIsLoading(false);
      return () => {
        cancelled = true;
      };
    }
    fetchArtifactResponse(artifact.sourceUrl)
      .then((res) => readArtifactText(res))
      .then((text) => {
        if (!cancelled) {
          if (cache.size >= CONTENT_CACHE_MAX) {
            // Map preserves insertion order — first key is the oldest.
            const oldest = cache.keys().next().value;
            if (oldest !== undefined) cache.delete(oldest);
          }
          cache.set(artifact.id, text);
          shownDocumentIdRef.current = artifact.documentId ?? artifact.id;
          setContent(text);
          setIsLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          shownDocumentIdRef.current = null;
          setError(err.message);
          setIsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [
    artifact.id,
    artifact.sourceUrl,
    artifact.documentId,
    classification.type,
    retryNonce,
  ]);

  return { content, pdfUrl, isLoading, error, scrollRef, retry };
}
