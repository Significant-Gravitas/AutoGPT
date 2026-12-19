"use client";

import type { LocalProject } from "@/app/api/__generated__/models/localProject";
import { useGetExperimentalListLocalExecutors } from "@/app/api/__generated__/endpoints/copilot/copilot";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { computerMenu } from "../EmptySession/components/ExecutionTargetPicker/helpers";
import {
  draftFromProject,
  emptyDraft,
  folderSummary,
  inputFromDraft,
  type ProjectDraft,
} from "./helpers";
import { ProjectEditorDialog } from "./ProjectEditorDialog";
import { useLocalProjects } from "./useLocalProjects";

const NO_MACHINES: ExecutorMachine[] = [];

interface Editing {
  projectID: string | null;
  draft: ProjectDraft;
}

// The person's saved projects: make one, change one, delete one.
export function ProjectsManager() {
  const projects = useLocalProjects();
  const [editing, setEditing] = useState<Editing | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  const machinesQuery = useGetExperimentalListLocalExecutors({
    query: { refetchInterval: 5_000 },
  });
  const machines =
    machinesQuery.data?.status === 200
      ? machinesQuery.data.data.executors
      : NO_MACHINES;
  const { options } = computerMenu(machines);
  const machineName = (machineID: string) =>
    options.find((option) => option.value === machineID)?.label ??
    "Computer offline";

  function startNew() {
    setEditing({
      projectID: null,
      draft: emptyDraft(machines[0]?.machine_id ?? ""),
    });
  }

  function handleSave(draft: ProjectDraft) {
    if (!editing) return;
    const started = editing;
    const input = inputFromDraft(draft);
    const saved = started.projectID
      ? projects.updateProject(started.projectID, input)
      : projects.createProject(input);
    // Close only the editor this save came from: the person may have
    // cancelled it and opened another project while the request ran.
    void saved.then((project) => {
      if (project)
        setEditing((current) => (current === started ? null : current));
    });
  }

  function handleDelete(project: LocalProject) {
    if (pendingDelete !== project.id) {
      setPendingDelete(project.id);
      return;
    }
    setPendingDelete(null);
    void projects.deleteProject(project.id);
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-start justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1">
          <Text variant="h3">Projects</Text>
          <Text variant="body" tone="muted">
            A project saves the folders and tools (venv, package manager) of
            work on one of your computers, so you can pick it when you start a
            chat instead of finding the folders again. Changing a project
            affects the next chat, not chats already running.
          </Text>
        </div>
        <Button
          type="button"
          variant="primary"
          size="small"
          onClick={startNew}
          disabled={machines.length === 0}
        >
          New project
        </Button>
      </div>

      {machines.length === 0 && !machinesQuery.isLoading ? (
        <Text role="status" variant="small" tone="muted">
          Connect a computer first. A project belongs to one of your computers.
        </Text>
      ) : null}

      {projects.isLoading ? (
        <Text role="status" variant="body" tone="muted">
          Loading your projects…
        </Text>
      ) : projects.isError ? (
        <Text role="alert" variant="body" tone="warning-strong">
          Could not load your projects. Try again in a moment.
        </Text>
      ) : projects.projects.length === 0 ? (
        <Text variant="body" tone="muted">
          No projects yet.
        </Text>
      ) : (
        <ul className="flex flex-col gap-2">
          {projects.projects.map((project) => (
            <li
              key={project.id}
              className="flex items-center justify-between gap-3 rounded-lg border border-border-base bg-surface p-3"
            >
              <div className="flex min-w-0 flex-col">
                <Text variant="body" weight="medium" className="truncate">
                  {project.name}
                </Text>
                <Text variant="small" tone="muted" className="truncate">
                  {machineName(project.machine_id)} · {folderSummary(project)}
                  {project.environments.length
                    ? ` · ${project.environments.length} environment${project.environments.length === 1 ? "" : "s"}`
                    : ""}
                </Text>
              </div>
              <div className="flex shrink-0 gap-2">
                <Button
                  type="button"
                  variant="secondary"
                  size="small"
                  aria-label={`Edit ${project.name}`}
                  onClick={() =>
                    setEditing({
                      projectID: project.id,
                      draft: draftFromProject(project),
                    })
                  }
                >
                  Edit
                </Button>
                <Button
                  type="button"
                  variant={pendingDelete === project.id ? "primary" : "ghost"}
                  size="small"
                  tone={pendingDelete === project.id ? undefined : "quiet"}
                  disabled={projects.isBusy}
                  aria-label={
                    pendingDelete === project.id
                      ? `Confirm delete ${project.name}`
                      : `Delete ${project.name}`
                  }
                  onClick={() => handleDelete(project)}
                >
                  {pendingDelete === project.id ? "Confirm delete" : "Delete"}
                </Button>
              </div>
            </li>
          ))}
        </ul>
      )}

      {editing ? (
        <ProjectEditorDialog
          isOpen
          title={editing.projectID ? "Edit project" : "New project"}
          initial={editing.draft}
          machines={machines}
          isMachineLocked={!!editing.projectID}
          isSaving={projects.isBusy}
          onOpenChange={(open) => {
            if (!open) setEditing(null);
          }}
          onSave={handleSave}
        />
      ) : null}
    </div>
  );
}
