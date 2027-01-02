import type { ApiError } from "@/lib/autogpt-server-api/helpers";
import { folderName } from "./components/EmptySession/components/ExecutionTargetPicker/helpers";
import { missingFoldersText } from "./components/Projects/helpers";
import { pickFoldersAgain } from "./pickFoldersAgain";
import type { NewChatExecutionTarget } from "./store";

type LocalTarget = Extract<NewChatExecutionTarget, { kind: "local" }>;

const NO_FOLDER = { browseID: null, directoryRef: null, displayPath: null };

// What to tell a person whose chat couldn't start on their computer, and what
// is left of their choice: all of it when only one folder was refused, as far
// as the folders can be picked again.
export async function refusedLocalStart(
  error: ApiError,
  target: LocalTarget,
  requestInit?: RequestInit,
) {
  const cleared = {
    ...target,
    ...NO_FOLDER,
    extraFolders: undefined,
    projectID: null,
    projectName: null,
  };
  if (error.response?.detail?.code === "PROJECT_UNAVAILABLE") {
    return {
      title: "Project not available",
      message: error.message,
      target: { ...target, projectID: null, projectName: null },
    };
  }
  // The connection is fine when a project's folders are gone, so the project
  // stays chosen for the person to fix.
  const missing = projectFoldersMissing(error);
  if (missing) {
    const message = [
      "None of this project's folders could be found on the computer. Edit the project or pick a folder instead.",
      missingFoldersText(missing),
    ]
      .filter(Boolean)
      .join(" ");
    return {
      title: "Project folders not found",
      message,
      target: { ...target },
    };
  }
  const refused = refusedFolder(error, target);
  if (!refused?.displayPath) {
    return {
      title: "Local PC connection changed",
      message:
        "The selected computer or folder changed. Reconnect it and choose the folder again.",
      target: { ...cleared, connectionID: null },
    };
  }
  const title = target.extraFolders?.length
    ? "One of your folders can't be used"
    : "That folder can't be used";
  const reason = `${folderName(refused.displayPath)}: ${error.message}`;
  // The first is refused before any pick is used up, so the others stand.
  if (refused === target) {
    return { title, message: reason, target: { ...target, ...NO_FOLDER } };
  }
  const picked = await pickFoldersAgain(target, requestInit);
  if (picked) return { title, message: reason, target: picked };
  const message = `${reason} Choose your folders again.`;
  return { title, message, target: cleared };
}

// The paths the computer could not open, when the conflict is a project whose
// folders are all gone; null for any other conflict.
function projectFoldersMissing(error: ApiError) {
  const detail = error.response?.detail;
  if (detail?.code !== "PROJECT_FOLDERS_MISSING") return null;
  const folders: unknown = detail.missing_folders;
  return Array.isArray(folders)
    ? folders.filter((path): path is string => typeof path === "string")
    : [];
}

// The folder a start was refused for, when it was for one: the target itself
// stands for its first.
function refusedFolder(error: ApiError, target: LocalTarget) {
  const directoryRef = error.response?.detail?.refused_directory_ref;
  if (!directoryRef) return undefined;
  return [target, ...(target.extraFolders ?? [])].find(
    (folder) => folder.directoryRef === directoryRef,
  );
}
