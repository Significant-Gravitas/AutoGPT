import { fileThumbnailURL } from "@/lib/api/fileThumbnails";
import type { WorkspaceFile } from "@/lib/api/workspace";

import { hasImageThumbnail } from "./listHelpers";
import { useAuthedImage } from "./useAuthedImage";

export function useFileThumbnail(file: WorkspaceFile) {
  return useAuthedImage(hasImageThumbnail(file) ? fileThumbnailURL(file.id) : null);
}
