import { postExperimentalListLocalExecutorDirectories } from "@/app/api/__generated__/endpoints/copilot/copilot";
import type { DirectoryEntry } from "@/app/api/__generated__/models/directoryEntry";
import type { DirectoryListRequest } from "@/app/api/__generated__/models/directoryListRequest";
import type { DirectoryListResponse } from "@/app/api/__generated__/models/directoryListResponse";

// How the chooser tells which folders a computer's own file manager hides.
// "marked": the computer says so for each folder. A computer whose app does
// not say yet sends no mark, and then: "dot-names" on macOS and Linux, which
// hide by a name that begins with a dot, something the chooser can see for
// itself; "unknown" on Windows, which hides by an attribute only the computer
// can read, so nothing is left out there and there is nothing to switch.
//
// The app says what is hidden (`hidden`) and which entry is the home folder
// (`home_ref`) from its first release after autogpt-platform-beta-v0.12.2.
// "dot-names", "unknown" and the first-entry rule in homeFolderOf are for
// apps from that release or before, and can go once none connects.
export type HiddenFolderRule = "marked" | "dot-names" | "unknown";

// Every kind of entry the app lists at a computer's top level besides the
// home folder: a Windows drive, a macOS volume, a WSL drive mount, a Linux
// removable disk (under /media/<user> or /run/media/<user>, nowhere else).
const DISK_PATH =
  /^(?:[A-Za-z]:\\?|\/Volumes\/[^/]+|\/mnt\/[A-Za-z]|\/(?:run\/)?media\/[^/]+\/[^/]+)$/;

export function marksHiddenFolders(roots: DirectoryListResponse) {
  return roots.entries.some((entry) => typeof entry.hidden === "boolean");
}

export function hiddenFolderRule(
  marksHidden: boolean,
  platform: string | undefined,
): HiddenFolderRule {
  if (marksHidden) return "marked";
  if (!platform || platform.toLowerCase() === "windows") return "unknown";
  return "dot-names";
}

// The computer's top level is never filtered.
export function shownFolders(
  listing: DirectoryListResponse | null,
  rule: HiddenFolderRule,
  showHidden: boolean,
) {
  const entries = listing?.entries ?? [];
  if (showHidden || !listing?.current) return entries;
  return entries.filter((entry) => !isHiddenFolder(entry, rule));
}

function isHiddenFolder(entry: DirectoryEntry, rule: HiddenFolderRule) {
  if (rule === "marked") return entry.hidden === true;
  if (rule === "dot-names") return entry.name.startsWith(".");
  return false;
}

// The person's home folder at the computer's top level: the one the computer
// names, and none where an app that names it names none (it marks hidden
// folders from the same version on). A computer whose app says neither yet
// lists the home folder first whenever it can be opened, so there it is the
// first entry unless that is a disk.
export function homeFolderOf(roots: DirectoryListResponse) {
  if (roots.home_ref) {
    return (
      roots.entries.find((entry) => entry.directory_ref === roots.home_ref) ??
      null
    );
  }
  if (marksHiddenFolders(roots)) return null;
  const first = roots.entries.at(0);
  return first && !DISK_PATH.test(first.path) ? first : null;
}

// Null where the home folder is not there or does not open as itself.
export async function openHomeFolder(
  machineID: string,
  connectionID: string,
  roots: DirectoryListResponse,
) {
  const home = homeFolderOf(roots);
  if (!home) return null;
  try {
    const listing = await browseLocalExecutorDirectory(machineID, {
      expected_connection_id: connectionID,
      browse_id: roots.browse_id,
      directory_ref: home.directory_ref,
    });
    const isHome =
      listing.connection_id === connectionID &&
      listing.browse_id === roots.browse_id &&
      listing.current?.directory_ref === home.directory_ref;
    return isHome ? listing : null;
  } catch {
    return null;
  }
}

export async function browseLocalExecutorDirectory(
  machineID: string,
  request: DirectoryListRequest,
) {
  const response = await postExperimentalListLocalExecutorDirectories(
    machineID,
    request,
  );
  if (response.status !== 200) {
    throw new Error("The computer returned an unexpected response");
  }
  return response.data;
}
