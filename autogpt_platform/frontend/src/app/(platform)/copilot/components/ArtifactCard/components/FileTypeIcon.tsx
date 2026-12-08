"use client";

import {
  Csv01Icon,
  Doc01Icon,
  File01Icon,
  FileScriptIcon,
  Gif01Icon,
  HtmlFile01Icon,
  Jpg01Icon,
  Mp301Icon,
  Mp401Icon,
  Pdf01Icon,
  Png01Icon,
  Ppt01Icon,
  Svg01Icon,
  Txt01Icon,
  Xls01Icon,
  Xml01Icon,
  Zip01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  /** The file's name; its extension picks the icon. */
  fileName: string;
  size?: number;
}

const ICONS: Record<string, IconSvgElement> = {
  pdf: Pdf01Icon,
  csv: Csv01Icon,
  xls: Xls01Icon,
  xlsx: Xls01Icon,
  doc: Doc01Icon,
  docx: Doc01Icon,
  txt: Txt01Icon,
  md: Txt01Icon,
  jpg: Jpg01Icon,
  jpeg: Jpg01Icon,
  png: Png01Icon,
  gif: Gif01Icon,
  svg: Svg01Icon,
  zip: Zip01Icon,
  html: HtmlFile01Icon,
  xml: Xml01Icon,
  ppt: Ppt01Icon,
  pptx: Ppt01Icon,
  mp4: Mp401Icon,
  mp3: Mp301Icon,
  json: FileScriptIcon,
};

// Lighter than the app's 2px icons: at this size the file sheets' inner
// lettering closes up at full weight.
const STROKE_WIDTH = 1.5;

/** The icon for a file's type, from its extension, in the colour of the
 *  thread's expert (`--expert-accent`, set by the transcript). */
export function FileTypeIcon({ fileName, size = 28 }: Props) {
  const dot = fileName.lastIndexOf(".");
  const extension = dot > 0 ? fileName.slice(dot + 1).toLowerCase() : "";

  return (
    <Icon
      aria-hidden
      icon={ICONS[extension] ?? File01Icon}
      size={size}
      strokeWidth={STROKE_WIDTH}
      className="shrink-0 text-(--expert-accent)"
    />
  );
}
