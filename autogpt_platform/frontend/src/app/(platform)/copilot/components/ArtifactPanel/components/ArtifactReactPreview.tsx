"use client";

import { useEffect, useState } from "react";
import { SandboxedHtmlFrame } from "@/components/contextual/SandboxedHtmlFrame/SandboxedHtmlFrame";
import { ArtifactSkeleton } from "./ArtifactSkeleton";
import {
  buildReactArtifactSrcDoc,
  collectPreviewStyles,
  transpileReactArtifactSource,
} from "./reactArtifactPreview";

interface Props {
  source: string;
  title: string;
}

export function ArtifactReactPreview({ source, title }: Props) {
  const [srcDoc, setSrcDoc] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    setSrcDoc(null);
    setError(null);

    transpileReactArtifactSource(source, title)
      .then((compiledCode) => {
        if (cancelled) return;
        setSrcDoc(
          buildReactArtifactSrcDoc(compiledCode, title, collectPreviewStyles()),
        );
      })
      .catch((nextError: unknown) => {
        if (cancelled) return;
        setError(
          nextError instanceof Error
            ? nextError.message
            : "Failed to build artifact preview",
        );
      });

    return () => {
      cancelled = true;
    };
  }, [source, title]);

  if (error) {
    return (
      <div className="flex flex-col gap-2 p-4">
        <p className="text-body font-medium text-error-foreground">
          Failed to render React preview
        </p>
        <pre className="rounded-md bg-error-surface p-3 font-mono text-caption break-words whitespace-pre-wrap text-error-foreground">
          {error}
        </pre>
      </div>
    );
  }

  if (!srcDoc) {
    return <ArtifactSkeleton />;
  }

  return (
    <SandboxedHtmlFrame
      html={srcDoc}
      className="h-full w-full border-0"
      title={`${title} preview`}
    />
  );
}
