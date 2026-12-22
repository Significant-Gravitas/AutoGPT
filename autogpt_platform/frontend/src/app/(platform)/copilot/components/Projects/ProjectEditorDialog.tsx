"use client";

import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import type { ProjectEnvironment } from "@/app/api/__generated__/models/projectEnvironment";
import { ProjectEnvironmentKind } from "@/app/api/__generated__/models/projectEnvironmentKind";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useState } from "react";
import { computerMenu } from "../EmptySession/components/ExecutionTargetPicker/helpers";
import {
  ENVIRONMENT_KIND_LABELS,
  MAX_PROJECT_ENVIRONMENTS,
  MAX_PROJECT_FOLDERS,
  draftProblem,
  parseFolders,
  type ProjectDraft,
} from "./helpers";

interface Props {
  isOpen: boolean;
  title: string;
  initial: ProjectDraft;
  machines: ExecutorMachine[];
  // The computer cannot change once folders are named for it.
  isMachineLocked: boolean;
  isSaving: boolean;
  onOpenChange: (open: boolean) => void;
  onSave: (draft: ProjectDraft) => void;
}

// An environment with no folder applies to the whole project.
const WHOLE_PROJECT = "__whole_project__";

const KIND_OPTIONS = Object.values(ProjectEnvironmentKind).map((kind) => ({
  value: kind,
  label: ENVIRONMENT_KIND_LABELS[kind],
}));

// The form is remounted for each project it opens on, so its fields start
// from that project and never carry over from the last one.
export function ProjectEditorDialog(props: Props) {
  return (
    <Dialog
      title={props.title}
      styling={{ maxWidth: "40rem", minWidth: "auto" }}
      controlled={{ isOpen: props.isOpen, set: props.onOpenChange }}
    >
      <Dialog.Content>
        <ProjectForm
          key={props.initial.name + props.initial.foldersText}
          {...props}
        />
      </Dialog.Content>
    </Dialog>
  );
}

function ProjectForm({
  initial,
  machines,
  isMachineLocked,
  isSaving,
  onOpenChange,
  onSave,
}: Props) {
  const [draft, setDraft] = useState<ProjectDraft>(initial);
  const [showProblem, setShowProblem] = useState(false);
  const problem = draftProblem(draft);
  const { options } = computerMenu(machines);
  const machineOptions = options.map((option) => ({
    value: option.value,
    label: option.label,
  }));
  if (
    draft.machineID &&
    !machineOptions.some((option) => option.value === draft.machineID)
  ) {
    machineOptions.push({
      value: draft.machineID,
      label: "This project's computer",
    });
  }
  const folders = parseFolders(draft.foldersText);
  const folderCount = folders.length;
  const folderOptions = [
    { value: WHOLE_PROJECT, label: "Whole project" },
    ...folders.map((folder) => ({ value: folder, label: folder })),
  ];

  function setEnvironment(index: number, change: Partial<ProjectEnvironment>) {
    setDraft((current) => ({
      ...current,
      environments: current.environments.map((environment, at) =>
        at === index ? { ...environment, ...change } : environment,
      ),
    }));
  }

  function addEnvironment() {
    setDraft((current) => ({
      ...current,
      environments: [
        ...current.environments,
        { label: "", kind: ProjectEnvironmentKind.python_venv },
      ],
    }));
  }

  function removeEnvironment(index: number) {
    setDraft((current) => ({
      ...current,
      environments: current.environments.filter((_, at) => at !== index),
    }));
  }

  function handleSave() {
    if (problem) {
      setShowProblem(true);
      return;
    }
    onSave(draft);
  }

  return (
    <div className="flex flex-col gap-4">
      <Input
        id="project-name"
        label="Name"
        size="small"
        value={draft.name}
        maxLength={120}
        disabled={isSaving}
        onChange={(event) => setDraft({ ...draft, name: event.target.value })}
      />
      <Select
        id="project-machine"
        label="Computer"
        size="small"
        value={draft.machineID}
        disabled={isMachineLocked || isSaving}
        placeholder="Choose a connected computer"
        options={machineOptions}
        onValueChange={(machineID) => setDraft({ ...draft, machineID })}
      />
      <Input
        id="project-folders"
        label="Folders"
        type="textarea"
        rows={4}
        size="small"
        disabled={isSaving}
        value={draft.foldersText}
        hint={`One full path per line, up to ${MAX_PROJECT_FOLDERS}. The first is where commands start (${folderCount} added).`}
        onChange={(event) =>
          setDraft({ ...draft, foldersText: event.target.value })
        }
      />
      <div className="flex flex-col gap-3">
        <Text variant="large" weight="medium">
          Environments
        </Text>
        <Text variant="small" tone="muted">
          Where the venv, package manager or other tools for this project live,
          so the expert uses the right ones. Do not put secrets here.
        </Text>
        {draft.environments.map((environment, index) => (
          <div
            key={index}
            className="flex flex-col gap-2 rounded-lg border border-border-base p-3"
          >
            <Input
              id={`project-env-${index}-label`}
              label="Label"
              size="small"
              value={environment.label}
              maxLength={80}
              disabled={isSaving}
              onChange={(event) =>
                setEnvironment(index, { label: event.target.value })
              }
            />
            <Select
              id={`project-env-${index}-kind`}
              label="Kind"
              size="small"
              value={environment.kind ?? ProjectEnvironmentKind.note}
              disabled={isSaving}
              options={KIND_OPTIONS}
              onValueChange={(kind) =>
                setEnvironment(index, { kind: kind as ProjectEnvironmentKind })
              }
            />
            {folders.length > 1 ? (
              <Select
                id={`project-env-${index}-folder`}
                label="Folder"
                size="small"
                value={
                  environment.folder && folders.includes(environment.folder)
                    ? environment.folder
                    : WHOLE_PROJECT
                }
                disabled={isSaving}
                options={folderOptions}
                onValueChange={(folder) =>
                  setEnvironment(index, {
                    folder: folder === WHOLE_PROJECT ? null : folder,
                  })
                }
              />
            ) : null}
            <Input
              id={`project-env-${index}-path`}
              label="Path"
              size="small"
              value={environment.path ?? ""}
              disabled={isSaving}
              onChange={(event) =>
                setEnvironment(index, { path: event.target.value })
              }
            />
            <Input
              id={`project-env-${index}-command`}
              label="Command"
              size="small"
              value={environment.command ?? ""}
              disabled={isSaving}
              onChange={(event) =>
                setEnvironment(index, { command: event.target.value })
              }
            />
            <Input
              id={`project-env-${index}-note`}
              label="Note"
              size="small"
              value={environment.note ?? ""}
              disabled={isSaving}
              onChange={(event) =>
                setEnvironment(index, { note: event.target.value })
              }
            />
            <div className="flex justify-end">
              <Button
                type="button"
                variant="ghost"
                size="small"
                tone="quiet"
                aria-label={`Remove environment ${environment.label || index + 1}`}
                disabled={isSaving}
                onClick={() => removeEnvironment(index)}
              >
                Remove
              </Button>
            </div>
          </div>
        ))}
        {draft.environments.length < MAX_PROJECT_ENVIRONMENTS ? (
          <div>
            <Button
              type="button"
              variant="secondary"
              size="small"
              disabled={isSaving}
              onClick={addEnvironment}
            >
              Add an environment
            </Button>
          </div>
        ) : null}
      </div>
      {showProblem && problem ? (
        <Text
          role="alert"
          variant="small"
          weight="medium"
          tone="warning-strong"
        >
          {problem}
        </Text>
      ) : null}
      <Dialog.Footer className="flex-wrap justify-end">
        <Button
          type="button"
          variant="secondary"
          size="small"
          onClick={() => onOpenChange(false)}
        >
          Cancel
        </Button>
        <Button
          type="button"
          variant="primary"
          size="small"
          loading={isSaving}
          disabled={isSaving}
          onClick={handleSave}
        >
          Save project
        </Button>
      </Dialog.Footer>
    </div>
  );
}
