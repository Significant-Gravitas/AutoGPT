"use client";

import { Text } from "@/components/atoms/Text/Text";
import { MessageLink } from "@/components/organisms/Message/components/MessageLink/MessageLink";
import { treatMedia } from "@/lib/media-sources";
import { OutsidePicturesContext } from "@/providers/known-pictures/known-pictures";
import { type ReactNode, useContext } from "react";

const NAMES = { image: "Image", video: "Video", audio: "Audio" };

interface Props {
  src: string;
  kind: keyof typeof NAMES;
  /** What to call it where it isn't drawn, if it has a name. */
  label?: string;
  /** Set where a link would sit in another. */
  insideLink?: boolean;
  /** The element that draws it. */
  children: ReactNode;
}

/** A picture, video or sound in an output, drawn where its address may load.
 *  Otherwise a link to it, which asks before leaving as a message's links do,
 *  or its name. */
export function OutputMedia({ src, kind, label, insideLink, children }: Props) {
  const allowOutside = useContext(OutsidePicturesContext);
  const treatment = treatMedia(src, { allowOutside });
  if (treatment === "draw") return <>{children}</>;
  const name = (
    <Text as="span" variant="body" tone="inherit">
      {label || NAMES[kind]}
    </Text>
  );
  if (treatment === "name" || insideLink) return name;
  return <MessageLink href={src}>{name}</MessageLink>;
}
