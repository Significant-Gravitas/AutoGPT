"use client";

import type { LocalProject } from "@/app/api/__generated__/models/localProject";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { ArrowDown01Icon, FolderLibraryIcon } from "@hugeicons/core-free-icons";
import Link from "next/link";
import { folderSummary } from "../../../../../Projects/helpers";

const NO_PROJECT = "none";

interface Props {
  // Only the projects on the computer the chat will run on.
  projects: LocalProject[];
  chosenID: string | null;
  chosenName: string | null;
  isLoading: boolean;
  // The lookup failed, which is not the same as having no projects.
  isError: boolean;
  onRetry: () => void;
  onOpenChange: (open: boolean) => void;
  onSelect: (project: LocalProject) => void;
  onClear: () => void;
}

// Picks a saved project in place of choosing folders by hand.
export function ProjectMenu({
  projects,
  chosenID,
  chosenName,
  isLoading,
  isError,
  onRetry,
  onOpenChange,
  onSelect,
  onClear,
}: Props) {
  function handleValueChange(value: string) {
    if (value === NO_PROJECT) {
      onClear();
      return;
    }
    const project = projects.find((item) => item.id === value);
    if (project) onSelect(project);
  }

  return (
    <DropdownMenu onOpenChange={onOpenChange}>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="row"
          tone="quiet"
          aria-label={
            chosenName
              ? `Project: ${chosenName}. Change project`
              : "Use a project"
          }
          leadingIcon={FolderLibraryIcon}
          rightIcon={<Icon icon={ArrowDown01Icon} size={14} aria-hidden />}
          className="min-w-0 shrink"
        >
          <span className="max-w-40 min-w-0 truncate">
            {chosenName ?? "Project"}
          </span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        className="max-h-[min(20rem,calc(50dvh-2rem))] w-72 max-w-[calc(100vw-2rem)] overflow-y-auto"
      >
        <DropdownMenuLabel>
          <Text variant="small" weight="medium" tone="muted" as="span">
            Start from a project
          </Text>
        </DropdownMenuLabel>
        <DropdownMenuRadioGroup
          value={chosenID ?? NO_PROJECT}
          onValueChange={handleValueChange}
        >
          <DropdownMenuRadioItem value={NO_PROJECT}>
            <span className="min-w-0 truncate">Pick folders myself</span>
          </DropdownMenuRadioItem>
          {projects.map((project) => (
            <DropdownMenuRadioItem
              key={project.id}
              value={project.id}
              textValue={project.name}
            >
              <span className="flex min-w-0 flex-1 items-center gap-1">
                <span className="min-w-0 truncate">{project.name}</span>
                <span className="shrink-0 text-foreground-secondary">
                  {folderSummary(project)}
                </span>
              </span>
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
        {isLoading ? (
          <div className="py-1.5 pr-2 pl-8">
            <Text role="status" variant="small" tone="muted">
              Looking for your projects…
            </Text>
          </div>
        ) : isError ? (
          <div className="flex flex-col items-start gap-1 py-1.5 pr-2 pl-8">
            <Text role="alert" variant="small" tone="warning-strong">
              Could not load your projects.
            </Text>
            <DropdownMenuItem
              onSelect={(event) => {
                event.preventDefault();
                onRetry();
              }}
            >
              Retry
            </DropdownMenuItem>
          </div>
        ) : projects.length === 0 ? (
          <div className="py-1.5 pr-2 pl-8">
            <Text variant="small" tone="muted">
              No projects on this computer yet.
            </Text>
          </div>
        ) : null}
        <DropdownMenuSeparator />
        <DropdownMenuItem inset asChild>
          <Link href="/settings/projects">Manage projects</Link>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
