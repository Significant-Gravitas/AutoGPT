"use client";

import {
  getListWorkspaceFoldersQueryKey,
  useListWorkspaceFolders,
} from "@/app/api/__generated__/endpoints/workspace/workspace";
import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { okData } from "@/app/api/helpers";
import { Text } from "@/components/atoms/Text/Text";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { cn } from "@/lib/utils";
import Link from "next/link";
import { useFilesScope } from "../../useFilesScope";
import { ancestorsOf } from "../WorkspaceFolders/folderTree";
import { getFileSource } from "./helpers";

interface Props {
  file: WorkspaceFileItem;
  /** The folder the listing is scoped to; its own files don't repeat it. */
  currentFolderId: string | null;
  className?: string;
}

/**
 * One muted line under a file's name that says where it lives: the source
 * (Otto, Builder, Upload), the chat it was made in, and, when the listing
 * spans folders (a search), its folder. It is what tells two files with the
 * same name apart.
 */
export function FileSource({ file, currentFolderId, className }: Props) {
  const source = getFileSource(file);
  const showFolder =
    Boolean(file.folder_id) && file.folder_id !== currentFolderId;
  const page = useFilesScope();
  // A folder is listed with its own team's, and the page can span teams.
  const { organizationId, teamId } = file.organization_id
    ? { organizationId: file.organization_id, teamId: file.team_id }
    : page;
  const { data } = useListWorkspaceFolders({
    query: {
      select: okData,
      enabled: showFolder && page.isReady,
      queryKey: getTeamScopedQueryKey(
        getListWorkspaceFoldersQueryKey(),
        organizationId,
        teamId,
      ),
    },
    request: getTenantRequestInit(organizationId, teamId, page.isReady),
  });
  const folderPath =
    showFolder && file.folder_id && data
      ? ancestorsOf(data.folders, file.folder_id)
          .map((folder) => folder.name)
          .join(" / ")
      : "";

  if (!source.label && !source.chat && !folderPath) return null;

  return (
    <Text
      variant="small"
      as="span"
      tone="muted"
      className={cn("flex min-w-0 items-center gap-1", className)}
      data-testid="artifacts-file-source"
    >
      {source.label ? (
        <span className="shrink-0" data-testid="artifacts-source-label">
          {source.label}
        </span>
      ) : null}
      {source.label && source.chat ? <span aria-hidden>·</span> : null}
      {source.chat ? (
        <Link
          href={source.chat.href}
          title={`Open chat: ${source.chat.title}`}
          aria-label={`Open chat: ${source.chat.title}`}
          className="pointer-events-auto truncate rounded-sm underline-offset-2 outline-none hover:text-foreground-strong hover:underline focus-visible:ring-2 focus-visible:ring-foreground-subtle"
          data-testid="artifacts-source-chat"
          onClick={(e) => e.stopPropagation()}
        >
          {source.chat.title}
        </Link>
      ) : null}
      {folderPath ? (
        <>
          {source.label || source.chat ? <span aria-hidden>·</span> : null}
          <span
            className="pointer-events-auto truncate"
            title={`In folder ${folderPath}`}
            data-testid="artifacts-source-folder"
          >
            in {folderPath}
          </span>
        </>
      ) : null}
    </Text>
  );
}
