import type { LocalProject } from "@/app/api/__generated__/models/localProject";
import type { LocalProjectInput } from "@/app/api/__generated__/models/localProjectInput";
import type { ProjectEnvironment } from "@/app/api/__generated__/models/projectEnvironment";
import { ProjectEnvironmentKind } from "@/app/api/__generated__/models/projectEnvironmentKind";

export const MAX_PROJECT_FOLDERS = 4;
export const MAX_PROJECT_ENVIRONMENTS = 20;

export const ENVIRONMENT_KIND_LABELS: Record<ProjectEnvironmentKind, string> = {
  python_venv: "Python venv",
  package_manager: "Package manager",
  note: "Note",
};

/** What the form holds while it is edited: folders as one path per line. */
export interface ProjectDraft {
  name: string;
  machineID: string;
  foldersText: string;
  environments: ProjectEnvironment[];
}

export function emptyDraft(machineID: string): ProjectDraft {
  return { name: "", machineID, foldersText: "", environments: [] };
}

export function draftFromProject(project: LocalProject): ProjectDraft {
  return {
    name: project.name,
    machineID: project.machine_id,
    foldersText: project.folders.map((folder) => folder.path).join("\n"),
    environments: project.environments,
  };
}

/** Folders the chat already uses, ready to be saved as a project. */
export function draftFromFolders(
  machineID: string,
  paths: string[],
): ProjectDraft {
  return { ...emptyDraft(machineID), foldersText: paths.join("\n") };
}

export function parseFolders(text: string): string[] {
  const seen = new Set<string>();
  const paths: string[] = [];
  for (const line of text.split("\n")) {
    const path = line.trim();
    if (!path || seen.has(path)) continue;
    seen.add(path);
    paths.push(path);
  }
  return paths;
}

function hasContent(environment: ProjectEnvironment) {
  return !!(
    environment.path?.trim() ||
    environment.command?.trim() ||
    environment.flags?.trim() ||
    environment.note?.trim() ||
    Object.keys(environment.variables ?? {}).length
  );
}

/** Why the draft cannot be saved yet, or null when it can. */
export function draftProblem(draft: ProjectDraft): string | null {
  if (!draft.name.trim()) return "Give the project a name.";
  if (!draft.machineID) return "Choose the computer the project is on.";
  const folders = parseFolders(draft.foldersText);
  if (folders.length === 0) return "Add at least one folder.";
  if (folders.length > MAX_PROJECT_FOLDERS) {
    return `A project can have up to ${MAX_PROJECT_FOLDERS} folders.`;
  }
  if (draft.environments.length > MAX_PROJECT_ENVIRONMENTS) {
    return `A project can have up to ${MAX_PROJECT_ENVIRONMENTS} environments.`;
  }
  for (const environment of draft.environments) {
    if (!environment.label.trim()) return "Give each environment a label.";
    if (!hasContent(environment)) {
      return `"${environment.label}" needs a path, a command or a note.`;
    }
  }
  return null;
}

function blankToNull(value: string | null | undefined) {
  const text = value?.trim();
  return text ? text : null;
}

export function inputFromDraft(draft: ProjectDraft): LocalProjectInput {
  const folders = parseFolders(draft.foldersText);
  return {
    name: draft.name.trim(),
    machine_id: draft.machineID,
    folders: folders.map((path) => ({ path })),
    environments: draft.environments.map((environment) => ({
      ...environment,
      label: environment.label.trim(),
      path: blankToNull(environment.path),
      command: blankToNull(environment.command),
      flags: blankToNull(environment.flags),
      note: blankToNull(environment.note),
      // An environment tied to a folder the edit removed would be refused.
      folder:
        environment.folder && folders.includes(environment.folder)
          ? environment.folder
          : null,
    })),
  };
}

/** The projects that can start a chat on the chosen computer. */
export function projectsForMachine(
  projects: LocalProject[],
  machineID: string | null | undefined,
) {
  if (!machineID) return [];
  return projects.filter((project) => project.machine_id === machineID);
}

export function folderSummary(project: LocalProject) {
  const count = project.folders.length;
  return count === 1 ? "1 folder" : `${count} folders`;
}

export function missingFoldersText(missing: string[] | undefined) {
  if (!missing?.length) return null;
  const names = missing.join(", ");
  return missing.length === 1
    ? `Folder not found on this computer: ${names}`
    : `Folders not found on this computer: ${names}`;
}
