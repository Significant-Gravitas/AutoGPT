"use client";

import { useRef, useState } from "react";
import { useMountEffect } from "@/hooks/useMountEffect";
import { wrapWithHeadInjection } from "@/lib/iframe-sandbox-csp";
import { isSharedPage } from "@/lib/share/page-policy";
import { PREVIEW_PATH, sendPreview } from "@/lib/share/preview-page";

const NO_REFERRER_META = `<meta name="referrer" content="no-referrer">`;

function safeBaseMarkup(html: string) {
  const template = document.createElement("template");
  template.innerHTML = html;
  const href = template.content
    .querySelector("base[href]")
    ?.getAttribute("href")
    ?.trim();
  const root = `${window.location.origin}/`;
  let resolved = root;
  try {
    resolved = new URL(href ?? "", root).href;
  } catch {
    // An invalid explicit base falls back to the app origin.
  }
  if (href === resolved) return "";

  const base = document.createElement("base");
  base.href = resolved;
  return base.outerHTML;
}

function sandboxedDocument(html: string) {
  return wrapWithHeadInjection(html, NO_REFERRER_META + safeBaseMarkup(html));
}

interface Props {
  html: string;
  title: string;
  className?: string;
}

/**
 * Runs untrusted HTML (scripts included) in an opaque-origin sandbox.
 *
 * The document loads from a `blob:` URL rather than `srcdoc`: a srcdoc
 * document takes the embedding page's URL as its base URL and referrer, so on
 * a page like `/share/chat/<token>` its scripts could read the token. A blob
 * document's URL, base URL and referrer carry no page path. A shared page loads
 * it from a page of its own instead, which carries none either.
 */
export function SandboxedHtmlFrame(props: Props) {
  const isShared =
    typeof window !== "undefined" && isSharedPage(window.location.pathname);
  return isShared ? (
    <SharedPageFrame key={props.html} {...props} />
  ) : (
    <BlobFrame key={props.html} {...props} />
  );
}

function SharedPageFrame({ html, title, className }: Props) {
  const frameRef = useRef<HTMLIFrameElement>(null);
  const [src, setSrc] = useState<string>();

  // The frame gets its address once this page listens for it.
  useMountEffect(() => {
    if (!frameRef.current) return;
    const stop = sendPreview(frameRef.current, sandboxedDocument(html));
    setSrc(PREVIEW_PATH);
    return stop;
  });

  return (
    <iframe
      ref={frameRef}
      sandbox="allow-scripts"
      referrerPolicy="no-referrer"
      src={src}
      className={className}
      title={title}
    />
  );
}

function BlobFrame({ html, title, className }: Props) {
  const [src, setSrc] = useState<string | null>(null);

  useMountEffect(() => {
    const url = URL.createObjectURL(
      new Blob([sandboxedDocument(html)], { type: "text/html;charset=utf-8" }),
    );
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  });

  if (!src) return <div className={className} />;

  return (
    <iframe
      sandbox="allow-scripts"
      referrerPolicy="no-referrer"
      src={src}
      className={className}
      title={title}
    />
  );
}
