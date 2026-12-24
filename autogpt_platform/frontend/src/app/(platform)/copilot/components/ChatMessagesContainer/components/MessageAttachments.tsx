import type { FileUIPart } from "ai";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import {
  globalRegistry,
  OutputItem,
} from "@/components/contextual/OutputRenderers";
import type { OutputMetadata } from "@/components/contextual/OutputRenderers";
import {
  ContentCard,
  ContentCardHeader,
  ContentCardTitle,
  ContentCardSubtitle,
} from "../../ToolAccordion/AccordionContent";
import { ArtifactCard } from "../../ArtifactCard/ArtifactCard";
import { isPreviewableImage } from "../../ArtifactPanel/helpers";
import type { ArtifactRef } from "../../../store";
import { filePartToArtifactRef } from "../helpers";
import { MessageImageThumbnail } from "./MessageImageThumbnail";
import {
  Download04Icon,
  File02Icon,
  Folder01Icon,
  LinkSquare01Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import Link from "next/link";
import { folderSummary } from "@/app/(platform)/artifacts/components/WorkspaceFolders/folderTree";
import type { WorkspaceFolderPartData } from "../../../helpers/workspaceAttachments";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  files: FileUIPart[];
  /** Folders attached to the message — a pointer for the model, never
   *  expanded into files, so they never take the ArtifactCard path. */
  folders?: WorkspaceFolderPartData[];
  isUser?: boolean;
  /** URL→file-ID pattern used by ``filePartToArtifactRef``.  Owner
   *  side defaults to the workspace-file URL shape; the public viewer
   *  passes a per-token pattern from ``lib/share/routes.ts``. */
  filePattern?: RegExp;
  /** Read-only mode — forwarded to ``ArtifactCard`` so clicks
   *  download instead of trying to open a panel that isn't mounted. */
  readOnly?: boolean;
  fileUrlBuilder?: (fileId: string) => string;
  organizationId?: string | null;
  teamId?: string | null;
}

function renderFileContent(
  file: FileUIPart,
  sourceUrl: string,
  organizationId?: string | null,
  teamId?: string | null,
): React.ReactNode | null {
  const metadata: OutputMetadata = {
    mimeType: file.mediaType,
    filename: file.filename,
    type: file.mediaType?.startsWith("image/")
      ? "image"
      : file.mediaType?.startsWith("video/")
        ? "video"
        : undefined,
    organizationId,
    teamId,
  };
  const renderer = globalRegistry.getRenderer(sourceUrl, metadata);
  if (!renderer) return null;
  return (
    <OutputItem value={sourceUrl} metadata={metadata} renderer={renderer} />
  );
}

export function MessageAttachments({
  files,
  folders = [],
  isUser,
  filePattern,
  readOnly,
  fileUrlBuilder,
  organizationId,
  teamId,
}: Props) {
  if (files.length === 0 && folders.length === 0) return null;

  const { images, otherFiles } = splitUserImages(
    files,
    isUser,
    filePattern,
    fileUrlBuilder,
  );

  return (
    <div className="mt-2 flex flex-col gap-2">
      {images.length > 0 && (
        <div className="flex flex-wrap justify-end gap-2">
          {images.map((image, i) => (
            <MessageImageThumbnail
              key={`image-${image.id}-${i}`}
              artifact={image}
              readOnly={readOnly}
            />
          ))}
        </div>
      )}
      {folders.map((folder) => (
        <FolderAttachmentCard
          key={folder.id}
          folder={folder}
          readOnly={readOnly}
        />
      ))}
      {otherFiles.map((file, i) => {
        const artifactRef = filePartToArtifactRef(
          file,
          isUser ? "user-upload" : "agent",
          filePattern,
          fileUrlBuilder,
        );
        if (artifactRef) {
          return (
            <ArtifactCard
              key={`artifact-${artifactRef.id}-${i}`}
              artifact={artifactRef}
              readOnly={readOnly}
            />
          );
        }
        const sourceUrl = file.url ?? "";
        const rendered = sourceUrl
          ? renderFileContent(file, sourceUrl, organizationId, teamId)
          : null;
        return rendered ? (
          <div
            key={`${file.filename}-${i}`}
            className={`inline-block rounded-lg border p-1.5 ${
              isUser
                ? "border-brand/70 bg-accent-surface"
                : "border-border-base bg-canvas"
            }`}
          >
            {rendered}
            <div
              className={`mt-1 flex items-center gap-1 px-0.5 text-caption ${
                isUser
                  ? "text-foreground-secondary"
                  : "text-foreground-tertiary"
              }`}
            >
              <OverflowText
                value={file.filename || "file"}
                inherit
                overflow="middle"
              />
              {sourceUrl && (
                <a
                  href={sourceUrl}
                  download
                  aria-label="Download file"
                  className="ml-auto shrink-0 opacity-50 hover:opacity-100"
                >
                  <Icon icon={Download04Icon} className="h-3.5 w-3.5" />
                </a>
              )}
            </div>
          </div>
        ) : isUser ? (
          <div
            key={`${file.filename}-${i}`}
            className="min-w-0 rounded-lg border border-brand/70 bg-accent-surface p-3"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <Icon
                  icon={File02Icon}
                  tone="subtle"
                  className="h-5 w-5 shrink-0"
                />
                <div className="min-w-0">
                  <OverflowText
                    value={file.filename || "file"}
                    variant="body"
                    weight="medium"
                    leading="5"
                    tone="emphasis"
                    overflow="middle"
                  />
                  <Text
                    variant="small"
                    mono
                    leading="4"
                    as="p"
                    tone="emphasis"
                    className="mt-0.5 truncate"
                  >
                    {file.mediaType || "file"}
                  </Text>
                </div>
              </div>
              {sourceUrl && (
                <a
                  href={sourceUrl}
                  download
                  aria-label="Download file"
                  className="shrink-0 text-brand hover:text-brand-hover"
                >
                  <Icon icon={Download04Icon} className="h-5 w-5" />
                </a>
              )}
            </div>
          </div>
        ) : (
          <ContentCard key={`${file.filename}-${i}`}>
            <ContentCardHeader
              action={
                sourceUrl ? (
                  <a
                    href={sourceUrl}
                    download
                    aria-label="Download file"
                    className="shrink-0 text-foreground-subtle hover:text-foreground-secondary"
                  >
                    <Icon icon={Download04Icon} className="h-5 w-5" />
                  </a>
                ) : undefined
              }
            >
              <div className="flex items-center gap-2">
                <Icon
                  icon={File02Icon}
                  tone="subtle"
                  className="h-5 w-5 shrink-0"
                />
                <div className="min-w-0">
                  <ContentCardTitle>{file.filename || "file"}</ContentCardTitle>
                  <ContentCardSubtitle>
                    {file.mediaType || "file"}
                  </ContentCardSubtitle>
                </div>
              </div>
            </ContentCardHeader>
          </ContentCard>
        );
      })}
    </div>
  );
}

/** Images the user sent show as pictures; everything else keeps its card. */
function splitUserImages(
  files: FileUIPart[],
  isUser: boolean | undefined,
  filePattern: RegExp | undefined,
  fileUrlBuilder: ((fileId: string) => string) | undefined,
) {
  const images: ArtifactRef[] = [];
  const otherFiles: FileUIPart[] = [];
  for (const file of files) {
    const ref =
      isUser && isPreviewableImage(file.mediaType)
        ? filePartToArtifactRef(
            file,
            "user-upload",
            filePattern,
            fileUrlBuilder,
          )
        : null;
    if (ref) images.push(ref);
    else otherFiles.push(file);
  }
  return { images, otherFiles };
}

function FolderAttachmentCard({
  folder,
  readOnly,
}: {
  folder: WorkspaceFolderPartData;
  readOnly?: boolean;
}) {
  return (
    <div className="flex min-w-0 items-center gap-3 rounded-lg border border-brand/70 bg-accent-surface p-3">
      <Icon icon={Folder01Icon} size={20} tone="body" className="shrink-0" />
      <div className="flex min-w-0 flex-1 flex-col">
        <Text
          variant="body"
          weight="medium"
          leading="5"
          as="span"
          tone="emphasis"
          className="truncate"
        >
          {folder.name}
        </Text>
        <Text variant="small" leading="4" as="span" tone="secondary">
          {/* The part counts direct files only, so zero is not "Empty". */}
          {folder.fileCount > 0
            ? `Folder · ${folderSummary(folder.fileCount, 0)}`
            : "Folder"}
        </Text>
      </div>
      {/* The share viewer has no Files page to send anyone to. */}
      {readOnly ? null : (
        <Link
          href={`/artifacts?folder=${encodeURIComponent(folder.id)}`}
          aria-label={`Open folder ${folder.name} in Files`}
          className="shrink-0 rounded-md p-1 text-foreground-tertiary transition-colors hover:bg-brand/50 hover:text-foreground-emphasis"
        >
          <Icon icon={LinkSquare01Icon} size={16} />
        </Link>
      )}
    </div>
  );
}
