import { File, Paths } from "expo-file-system";

import type { PickedFile } from "@/features/chat/attachmentHelpers";

import { isOwnCopy } from "./helpers";

/** Deletes the copies a share left in the app's own folders once it is sent or dropped. */
export function discardSharedCopies(files: PickedFile[]) {
  const roots = ownFolders();
  for (const file of files) {
    if (!isOwnCopy(file.uri, roots)) continue;
    try {
      new File(file.uri).delete();
    } catch {
      // Already gone.
    }
  }
}

function ownFolders() {
  const roots = [Paths.cache.uri];
  try {
    for (const folder of Object.values(Paths.appleSharedContainers)) {
      roots.push(folder.uri);
    }
  } catch {
    // No App Group on this platform.
  }
  return roots;
}
