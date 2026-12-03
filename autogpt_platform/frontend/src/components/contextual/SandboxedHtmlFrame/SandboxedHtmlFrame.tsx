"use client";

import { useState } from "react";
import { useMountEffect } from "@/hooks/useMountEffect";
import { wrapWithHeadInjection } from "@/lib/iframe-sandbox-csp";

const NO_REFERRER_META = `<meta name="referrer" content="no-referrer">`;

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
    const template = document.createElement("template");
    template.innerHTML = html;
    const fallbackBase = template.content.querySelector("base[href]")
      ? ""
      : `<base href="${window.location.origin}/">`;
    const url = URL.createObjectURL(
      new Blob([wrapWithHeadInjection(html, NO_REFERRER_META + fallbackBase)], {
        type: "text/html;charset=utf-8",
      }),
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
