import { useState, type ReactNode } from "react";
import { pictureURL, type FileRef } from "./helpers";

interface Props {
  fileRef: FileRef;
  width: number;
  className: string;
  /** Shown in its place when it can't be drawn; nothing when absent. */
  fallback?: ReactNode;
}

/** A file's preview, gone when the route can't draw it (an image past its
 *  pixel limit), so the file shows by name instead of as a broken picture. */
export function FilePicture({ fileRef, width, className, fallback }: Props) {
  const [failed, setFailed] = useState<string | null>(null);
  if (failed === fileRef.file_id) return fallback ?? null;
  return (
    // eslint-disable-next-line @next/next/no-img-element -- the preview route sizes the picture
    <img
      src={pictureURL(fileRef, width)}
      alt={fileRef.name}
      loading="lazy"
      className={className}
      onError={() => setFailed(fileRef.file_id)}
    />
  );
}
