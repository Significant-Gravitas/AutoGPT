"use client";

import { useState } from "react";
import { useMountEffect } from "@/hooks/useMountEffect";
import { wrapWithHeadInjection } from "@/lib/iframe-sandbox-csp";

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
 * document's URL, base URL and referrer carry no page path.
 */
export function SandboxedHtmlFrame(props: Props) {
  return <BlobFrame key={props.html} {...props} />;
}

function BlobFrame({ html, title, className }: Props) {
  const [src, setSrc] = useState<string | null>(null);

  useMountEffect(() => {
    const url = URL.createObjectURL(
      new Blob(
        [wrapWithHeadInjection(html, NO_REFERRER_META + safeBaseMarkup(html))],
        { type: "text/html;charset=utf-8" },
      ),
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
