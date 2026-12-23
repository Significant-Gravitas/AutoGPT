"use client";

import { OutsidePicturesContext } from "@/components/molecules/ExpertAvatar/KnownPicturesOnly";
import { treatMedia } from "@/lib/media-sources";
import { type ReactNode, useContext } from "react";

interface Props {
  src: string;
  /** What to call it where it isn't drawn; its address when there's no name. */
  label?: string;
  /** Set where a link would sit in another. */
  insideLink?: boolean;
  /** The element that draws it. */
  children: ReactNode;
}

/** A picture, video or sound in an output, drawn where its address may load,
 *  and otherwise a link to it or its name. */
export function OutputMedia({ src, label, insideLink, children }: Props) {
  const allowOutside = useContext(OutsidePicturesContext);
  const treatment = treatMedia(src, { allowOutside });
  if (treatment === "draw") return <>{children}</>;
  if (treatment === "name" || insideLink) return <>{label || src}</>;
  return (
    <a
      href={src}
      target="_blank"
      rel="noopener noreferrer"
      className="text-info-foreground underline"
    >
      {label || src}
    </a>
  );
}
