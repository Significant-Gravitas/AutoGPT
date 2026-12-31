"use client";

import { okData } from "@/app/api/helpers";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useListCopilotSharedFiles } from "@/services/skills/scoped-queries";
import { SharedFileRow } from "./SharedFileRow";
import { SharedFilesUpload } from "./SharedFilesUpload";

export function SharedFiles() {
  const {
    data: files = [],
    isLoading,
    error,
  } = useListCopilotSharedFiles(undefined, {
    query: { select: (res) => okData(res) ?? [] },
  });

  return (
    <div
      className="flex flex-col gap-3 rounded-2xl border border-border-base bg-surface p-4"
      data-testid="shared-files"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex min-w-0 flex-col gap-1">
          <Text variant="h4" as="h3">
            Shared files
          </Text>
          <Text variant="small" tone="muted">
            References and scripts that several skills use. Skills point at them
            as ../_shared/ followed by the file&apos;s path, or list the paths
            under shared: in the SKILL.md frontmatter.
          </Text>
        </div>
        <SharedFilesUpload />
      </div>
      {error ? (
        <ErrorCard
          responseError={{ message: "Failed to load shared files" }}
          context="shared files"
        />
      ) : isLoading ? (
        <div className="flex justify-center py-4">
          <LoadingSpinner />
        </div>
      ) : files.length === 0 ? (
        <Text variant="small" tone="muted">
          No shared files yet.
        </Text>
      ) : (
        <ul
          className="max-h-96 divide-y divide-separator overflow-y-auto"
          aria-label="Shared files"
        >
          {files.map((file) => (
            <SharedFileRow key={file.path} file={file} />
          ))}
        </ul>
      )}
    </div>
  );
}
