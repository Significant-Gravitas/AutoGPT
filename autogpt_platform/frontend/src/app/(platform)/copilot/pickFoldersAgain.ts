import { postExperimentalListLocalExecutorDirectories } from "@/app/api/__generated__/endpoints/copilot/copilot";
import type { DirectoryEntry } from "@/app/api/__generated__/models/directoryEntry";
import type { DirectoryListRequest } from "@/app/api/__generated__/models/directoryListRequest";
import type { NewChatExecutionTarget } from "./store";

type LocalTarget = Extract<NewChatExecutionTarget, { kind: "local" }>;

// The computer takes each pick once, so a start that was refused for one
// folder has used up the others. This picks the same folders again, by the
// paths the person chose. One that can't be found keeps its old pick, and is
// refused again if it is sent. Null when the first folder can't be found.
export async function pickFoldersAgain(
  target: LocalTarget,
  requestInit?: RequestInit,
): Promise<LocalTarget | null> {
  const [first, ...extras] = await Promise.all(
    [target, ...(target.extraFolders ?? [])].map((folder) =>
      findFolder(target, folder.displayPath, requestInit).catch(() => null),
    ),
  );
  if (!first) return null;
  return {
    ...target,
    ...first,
    extraFolders: target.extraFolders?.map((folder, index) => ({
      ...folder,
      ...extras[index],
    })),
  };
}

// Down from the computer's top folders to *path*, one listing at a time.
async function findFolder(
  target: LocalTarget,
  path: string | null,
  requestInit?: RequestInit,
) {
  const { machineID, connectionID } = target;
  if (!machineID || !connectionID || !path) return null;

  async function list(request: Partial<DirectoryListRequest>) {
    const response = await postExperimentalListLocalExecutorDirectories(
      machineID!,
      {
        expected_connection_id: connectionID!,
        browse_id: null,
        directory_ref: null,
        ...request,
      },
      requestInit,
    );
    if (response.status !== 200) throw new Error("Could not list the folders");
    return response.data;
  }

  let listing = await list({});
  let reached = "";
  while (true) {
    const next: DirectoryEntry | undefined = listing.entries
      .filter((entry) => isInside(path, entry.path))
      .sort((a, b) => b.path.length - a.path.length)[0];
    if (next && next.path.length > reached.length) {
      if (next.path === path) {
        return {
          browseID: listing.browse_id,
          directoryRef: next.directory_ref,
        };
      }
      reached = next.path;
      listing = await list({
        browse_id: listing.browse_id,
        directory_ref: next.directory_ref,
      });
    } else if (listing.current && listing.next_cursor) {
      listing = await list({
        browse_id: listing.browse_id,
        directory_ref: listing.current.directory_ref,
        cursor: listing.next_cursor,
      });
    } else {
      return null;
    }
  }
}

function isInside(path: string, folder: string) {
  if (path === folder) return true;
  // Only a top folder ("/", "C:\\") ends with its separator.
  const start = folder.replace(/[\\/]$/, "");
  return path.startsWith(`${start}/`) || path.startsWith(`${start}\\`);
}
