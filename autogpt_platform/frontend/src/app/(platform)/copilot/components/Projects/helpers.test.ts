import type { LocalProject } from "@/app/api/__generated__/models/localProject";
import { describe, expect, it } from "vitest";
import {
  draftFromFolders,
  draftFromProject,
  draftProblem,
  folderSummary,
  inputFromDraft,
  missingFoldersText,
  parseFolders,
  projectsForMachine,
} from "./helpers";

const PROJECT: LocalProject = {
  id: "p1",
  name: "Storefront",
  machine_id: "machine-1",
  folders: [{ path: "/work/app" }, { path: "/work/docs" }],
  environments: [
    {
      label: "venv",
      kind: "python_venv",
      path: "/work/app/.venv",
      folder: "/work/app",
    },
  ],
  created_at: new Date("2026-12-19T10:00:00Z"),
  updated_at: new Date("2026-12-19T10:00:00Z"),
};

describe("project drafts", () => {
  it("reads folders one per line, dropping blanks and repeats", () => {
    expect(parseFolders(" /a \n\n/b\n/a\n")).toEqual(["/a", "/b"]);
  });

  it("round-trips a saved project through the form", () => {
    const draft = draftFromProject(PROJECT);
    expect(draftProblem(draft)).toBeNull();
    expect(inputFromDraft(draft)).toMatchObject({
      name: "Storefront",
      machine_id: "machine-1",
      folders: [{ path: "/work/app" }, { path: "/work/docs" }],
      environments: [{ label: "venv", folder: "/work/app" }],
    });
  });

  it("starts a draft from the folders a chat already uses", () => {
    const draft = draftFromFolders("machine-1", ["/a", "/b"]);
    expect(draft.foldersText).toBe("/a\n/b");
    expect(draftProblem(draft)).toBe("Give the project a name.");
    expect(draftProblem({ ...draft, name: "Mine" })).toBeNull();
  });

  it("asks for what is missing before saving", () => {
    const ok = draftFromProject(PROJECT);
    expect(draftProblem({ ...ok, name: "  " })).toBe(
      "Give the project a name.",
    );
    expect(draftProblem({ ...ok, foldersText: "" })).toBe(
      "Add at least one folder.",
    );
    expect(draftProblem({ ...ok, foldersText: "/1\n/2\n/3\n/4\n/5" })).toBe(
      "A project can have up to 4 folders.",
    );
    expect(draftProblem({ ...ok, environments: [{ label: "empty" }] })).toBe(
      `"empty" needs a path, a command or a note.`,
    );
  });

  it("drops an environment's folder that the edit removed", () => {
    const draft = {
      ...draftFromProject(PROJECT),
      foldersText: "/work/docs",
    };
    expect(inputFromDraft(draft).environments?.[0].folder).toBeNull();
  });
});

describe("project lists", () => {
  it("keeps the projects on the chosen computer only", () => {
    const other = { ...PROJECT, id: "p2", machine_id: "machine-2" };
    expect(projectsForMachine([PROJECT, other], "machine-1")).toEqual([
      PROJECT,
    ]);
    expect(projectsForMachine([PROJECT, other], null)).toEqual([]);
  });

  it("says how many folders a project has", () => {
    expect(folderSummary(PROJECT)).toBe("2 folders");
    expect(folderSummary({ ...PROJECT, folders: [{ path: "/a" }] })).toBe(
      "1 folder",
    );
  });

  it("names the folders that were not found", () => {
    expect(missingFoldersText(undefined)).toBeNull();
    expect(missingFoldersText(["/gone"])).toBe(
      "Folder not found on this computer: /gone",
    );
    expect(missingFoldersText(["/a", "/b"])).toBe(
      "Folders not found on this computer: /a, /b",
    );
  });
});
