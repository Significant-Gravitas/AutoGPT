import {
  BracesIcon,
  CodeIcon,
  File02Icon,
  FileEmpty02Icon,
  Image01Icon,
  Pdf01Icon,
  Presentation01Icon,
  TableIcon,
  Video01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { fetchArtifactResource } from "@/app/(platform)/copilot/components/ArtifactPanel/artifactRequest";
import type { ArtifactRef } from "@/app/(platform)/copilot/store";
import { getBuilderHref, getCopilotHref } from "@/services/org-team/builder";
import {
  getGetWorkspaceStorageUsageQueryKey,
  getListWorkspaceFoldersQueryKey,
} from "@/app/api/__generated__/endpoints/workspace/workspace";
import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import type { QueryClient } from "@tanstack/react-query";
import { ARTIFACTS_LIST_QUERY_KEY } from "../../useArtifactsPage";

export type FileOrigin =
  | { kind: "session"; sessionId: string; href: string }
  | { kind: "builder"; href: string };

const SESSION_PATH_RE = /^\/sessions\/([^/]+)\//;

export function deriveFileOrigin(
  filePath: string | undefined,
  organizationId: string | null = null,
  teamId: string | null = null,
): FileOrigin {
  const match = (filePath ?? "").match(SESSION_PATH_RE);
  if (match) {
    const sessionId = match[1];
    return {
      kind: "session",
      sessionId,
      href: getCopilotHref(sessionId, organizationId, teamId),
    };
  }
  return {
    kind: "builder",
    href: getBuilderHref({ organizationId, teamId }),
  };
}

export interface FileSourceInfo {
  /** Where the file came from, for files no expert badge already names. */
  label: string | null;
  /** The chat the file was made in; null when there is none to open. */
  chat: { title: string; href: string } | null;
}

export const UNTITLED_CHAT_LABEL = "Untitled chat";
const UNAVAILABLE_CHAT_LABEL = "Chat unavailable";

/**
 * Says which chat, or which part of the product, a file came from, so rows
 * with the same name can be told apart. Files made in an expert's chat are
 * named by the expert badge, so they only get the chat here.
 */
export function getFileSource(
  file: Pick<
    WorkspaceFileItem,
    | "path"
    | "origin"
    | "expert_id"
    | "session_id"
    | "session_title"
    | "organization_id"
    | "team_id"
  >,
): FileSourceInfo {
  if (file.session_id) {
    return {
      label: file.expert_id ? null : "Otto",
      chat: {
        title: file.session_title?.trim() || UNTITLED_CHAT_LABEL,
        href: getCopilotHref(
          file.session_id,
          file.organization_id ?? null,
          file.team_id ?? null,
        ),
      },
    };
  }
  // The API leaves out a chat the viewer can't open here, whether it was
  // deleted or belongs to someone else, so the label claims neither.
  if (deriveFileOrigin(file.path).kind === "session") {
    return {
      label: file.expert_id ? null : UNAVAILABLE_CHAT_LABEL,
      chat: null,
    };
  }
  return {
    label: file.origin === "uploaded" ? "Upload" : "Builder",
    chat: null,
  };
}

export function getFileDownloadUrl(fileId: string): string {
  return `/api/proxy/api/workspace/files/${encodeURIComponent(fileId)}/download`;
}

// Fetches the file as a blob and triggers a browser download. Throws on a
// non-OK response so callers can surface the error (toast) and toggle their
// own loading state.
export async function downloadFileBlob(
  fileId: string,
  fileName: string,
  organizationId?: string | null,
  teamId?: string | null,
): Promise<void> {
  const sourceUrl = getFileDownloadUrl(fileId);
  const baseArtifact: ArtifactRef = {
    id: fileId,
    title: fileName,
    mimeType: null,
    sourceUrl,
    origin: "agent",
  };
  const res =
    organizationId === undefined && teamId === undefined
      ? await fetch(sourceUrl)
      : await fetchArtifactResource({
          ...baseArtifact,
          organizationId: organizationId ?? null,
          teamId: teamId ?? null,
        });
  if (!res.ok) throw new Error(`Download failed: ${res.status}`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Defer revocation so browsers (Firefox/Edge) have time to start the download.
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

export function fetchWorkspaceFileResource(
  file: WorkspaceFileItem,
  sourceUrl: string,
): Promise<Response> {
  return fetchArtifactResource({
    id: file.id,
    title: file.name,
    mimeType: file.mime_type ?? null,
    sourceUrl,
    origin: file.origin === "uploaded" ? "user-upload" : "agent",
    sizeBytes: file.size_bytes,
    organizationId: file.organization_id ?? null,
    teamId: file.team_id ?? null,
  });
}

export function getFilePreviewUrl(
  fileId: string,
  opts: { width?: number; bytes?: number },
): string {
  const params = new URLSearchParams();
  if (opts.width) params.set("w", String(opts.width));
  if (opts.bytes) params.set("bytes", String(opts.bytes));
  const query = params.toString();
  const base = `/api/proxy/api/workspace/files/${encodeURIComponent(fileId)}/preview`;
  return query ? `${base}?${query}` : base;
}

const BYTE_UNITS = ["B", "KB", "MB", "GB", "TB"] as const;

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const exp = Math.min(
    BYTE_UNITS.length - 1,
    Math.floor(Math.log(bytes) / Math.log(1024)),
  );
  const value = bytes / Math.pow(1024, exp);
  const formatted = exp === 0 ? value.toFixed(0) : value.toFixed(1);
  return `${formatted} ${BYTE_UNITS[exp]}`;
}

export function formatRelativeDate(input: string | Date): string {
  const date = input instanceof Date ? input : new Date(input);
  if (Number.isNaN(date.getTime())) return "—";

  const diffMs = Date.now() - date.getTime();
  const diffMin = Math.floor(diffMs / 60_000);
  if (diffMin < 1) return "just now";
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  if (diffDay < 7) return `${diffDay}d ago`;

  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year:
      date.getFullYear() === new Date().getFullYear() ? undefined : "numeric",
  });
}

// Source-code extensions whose MIME type is ambiguous or actively misleading
// in the browser/OS database — most notably `.ts`, which resolves to
// `video/mp2t` (MPEG transport stream) and would otherwise render as a video.
// Classifying these by extension keeps source files out of the media path.
// Mirrors the copilot ArtifactPanel classifier, which is also extension-first.
const CODE_EXTENSIONS = new Set([
  "ts",
  "tsx",
  "js",
  "jsx",
  "mjs",
  "cjs",
  "mts",
  "cts",
  "py",
  "rb",
  "go",
  "rs",
  "java",
  "kt",
  "kts",
  "c",
  "h",
  "cpp",
  "cc",
  "hpp",
  "cs",
  "php",
  "swift",
  "scala",
  "sh",
  "bash",
  "zsh",
  "css",
  "scss",
  "sass",
  "less",
  "sql",
  "yaml",
  "yml",
  "toml",
  "ini",
  "vue",
  "svelte",
  "dart",
  "lua",
  "r",
]);

export function isCodeFile(fileName: string | undefined): boolean {
  const ext = (fileName ?? "").toLowerCase().match(/\.([a-z0-9]+)$/);
  return ext ? CODE_EXTENSIONS.has(ext[1]) : false;
}

type OfficeDocKind = "presentation" | "document" | "spreadsheet";

// Extension first: an office file stored with a wrong MIME (e.g. text/plain)
// must still read as an office document.
function getOfficeDocKind(
  mimeType: string,
  fileName: string,
): OfficeDocKind | null {
  if (/\.pptx?$/.test(fileName)) return "presentation";
  if (/\.docx?$/.test(fileName)) return "document";
  if (/\.xlsx?$/.test(fileName)) return "spreadsheet";
  if (mimeType.includes("presentationml") || mimeType.includes("powerpoint"))
    return "presentation";
  if (mimeType.includes("wordprocessingml") || mimeType.includes("msword"))
    return "document";
  return null;
}

const OFFICE_LABEL: Record<OfficeDocKind, string> = {
  presentation: "Presentation",
  document: "Document",
  spreadsheet: "Spreadsheet",
};

const OFFICE_ICON: Record<OfficeDocKind, IconSvgElement> = {
  presentation: Presentation01Icon,
  document: File02Icon,
  spreadsheet: TableIcon,
};

export function getFileTypeLabel(
  mimeType: string | undefined,
  fileName?: string,
): string {
  if (isCodeFile(fileName)) return "Code";
  const mt = (mimeType ?? "").toLowerCase();
  const officeKind = getOfficeDocKind(mt, (fileName ?? "").toLowerCase());
  if (officeKind) return OFFICE_LABEL[officeKind];
  if (mt.startsWith("image/")) return "Image";
  if (mt.startsWith("video/")) return "Video";
  if (mt.startsWith("audio/")) return "Audio";
  if (mt.includes("pdf")) return "PDF document";
  if (mt.includes("html") || mt.includes("xhtml")) return "Web page";
  if (mt.includes("csv")) return "Spreadsheet";
  if (mt.includes("spreadsheet") || mt.includes("excel")) return "Spreadsheet";
  if (mt.includes("json")) return "JSON data";
  if (mt.includes("markdown")) return "Markdown";
  if (mt.includes("text")) return "Document";
  return "Generated file";
}

export function getFileTypeIcon(
  mimeType: string | undefined,
  fileName?: string,
): IconSvgElement {
  if (isCodeFile(fileName)) return CodeIcon;
  const mt = (mimeType ?? "").toLowerCase();
  const officeKind = getOfficeDocKind(mt, (fileName ?? "").toLowerCase());
  if (officeKind) return OFFICE_ICON[officeKind];
  if (mt.startsWith("image/")) return Image01Icon;
  if (mt.startsWith("video/")) return Video01Icon;
  if (mt.includes("pdf")) return Pdf01Icon;
  if (mt.includes("html") || mt.includes("xhtml")) return CodeIcon;
  if (
    mt.includes("csv") ||
    mt.includes("spreadsheet") ||
    mt.includes("excel")
  ) {
    return TableIcon;
  }
  if (mt.includes("json")) return BracesIcon;
  if (mt.includes("text") || mt.includes("markdown")) return File02Icon;
  return FileEmpty02Icon;
}

export type PreviewKind =
  | "image"
  | "video"
  | "pdf"
  | "office"
  | "csv"
  | "json"
  | "markdown"
  | "ics"
  | "vcard"
  | "text"
  | "none";

// These ceilings mirror the backend preview limits exactly, so we never fire
// a preview request for a file the backend would reject (it shows an
// illustration instead). Keep in sync with PREVIEW_MAX_* in backend preview.py.
const MAX_IMAGE_PREVIEW_BYTES = 10_000_000;
const MAX_VIDEO_PREVIEW_BYTES = 500_000_000;
const MAX_DOC_PREVIEW_BYTES = 50_000_000;
const MAX_TEXT_PREVIEW_BYTES = 50_000_000;
// ICS/VCF are parsed whole on the client, so cap the download size.
const MAX_STRUCTURED_PREVIEW_BYTES = 110_000;

const OFFICE_MIMES = new Set([
  "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
]);

function isOfficeFile(mime: string, name: string): boolean {
  return (
    OFFICE_MIMES.has(mime) ||
    name.endsWith(".pptx") ||
    name.endsWith(".docx") ||
    name.endsWith(".xlsx")
  );
}

export function getPreviewKind(
  mimeType: string | undefined,
  sizeBytes: number,
  fileName?: string,
): PreviewKind {
  const mt = (mimeType ?? "").toLowerCase();
  const name = (fileName ?? "").toLowerCase();

  // Extension-first for source code: `.ts` & friends carry misleading MIME
  // types (e.g. `video/mp2t`). Render them as a generic file card, not media.
  if (isCodeFile(name)) {
    return sizeBytes > MAX_TEXT_PREVIEW_BYTES ? "none" : "text";
  }

  if (mt.startsWith("image/") && !mt.includes("svg")) {
    return sizeBytes > MAX_IMAGE_PREVIEW_BYTES ? "none" : "image";
  }
  if (mt.startsWith("video/")) {
    return sizeBytes > MAX_VIDEO_PREVIEW_BYTES ? "none" : "video";
  }
  if (mt === "application/pdf" || name.endsWith(".pdf")) {
    return sizeBytes > MAX_DOC_PREVIEW_BYTES ? "none" : "pdf";
  }
  if (isOfficeFile(mt, name)) {
    return sizeBytes > MAX_DOC_PREVIEW_BYTES ? "none" : "office";
  }
  if (mt.includes("calendar") || name.endsWith(".ics")) {
    return sizeBytes > MAX_STRUCTURED_PREVIEW_BYTES ? "none" : "ics";
  }
  if (mt.includes("vcard") || name.endsWith(".vcf")) {
    return sizeBytes > MAX_STRUCTURED_PREVIEW_BYTES ? "none" : "vcard";
  }

  // csv/json/text fetch only the first few KB, but still skip absurdly large
  // files to match the backend's text ceiling.
  if (sizeBytes > MAX_TEXT_PREVIEW_BYTES) return "none";
  if (mt.includes("csv") || name.endsWith(".csv")) return "csv";
  if (mt.includes("json") || name.endsWith(".json")) return "json";
  if (
    mt.includes("markdown") ||
    name.endsWith(".md") ||
    name.endsWith(".markdown") ||
    name.endsWith(".mdx")
  ) {
    return "markdown";
  }
  if (
    mt.startsWith("text/") ||
    mt.includes("html") ||
    mt.includes("xhtml") ||
    mt.includes("xml") ||
    mt.includes("javascript") ||
    mt.includes("typescript") ||
    mt.includes("yaml")
  ) {
    return "text";
  }
  return "none";
}

export function formatDayLabel(input: string | Date): string {
  const date = input instanceof Date ? input : new Date(input);
  if (Number.isNaN(date.getTime())) return "—";

  const now = new Date();
  const startOfToday = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate(),
  ).getTime();
  const startOfDay = new Date(
    date.getFullYear(),
    date.getMonth(),
    date.getDate(),
  ).getTime();
  const dayDiff = Math.round((startOfToday - startOfDay) / 86_400_000);
  if (dayDiff === 0) return "Today";
  if (dayDiff === 1) return "Yesterday";

  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: date.getFullYear() === now.getFullYear() ? undefined : "numeric",
  });
}

export function formatFullDate(input: string | Date): string {
  const date = input instanceof Date ? input : new Date(input);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

// image / pdf / office all get a WebP thumbnail from the preview endpoint.
export function hasImageThumbnail(kind: PreviewKind): boolean {
  return kind === "image" || kind === "pdf" || kind === "office";
}

export function getEmptyMessage(opts: {
  hasSearchTerm: boolean;
  isInFolder: boolean;
  /** Child folders are listed above the empty files area. */
  hasFolders: boolean;
  hasExpertFilter?: boolean;
  expertName?: string | null;
}): string {
  if (opts.hasSearchTerm) return "No files match your search";
  if (opts.hasExpertFilter) {
    // "yet" is only true of a workspace with nowhere else to look; anywhere
    // with folders or inside one, the files may simply be elsewhere.
    if (!opts.isInFolder && !opts.hasFolders)
      return "No files from this expert yet";
    return `No files from ${opts.expertName ?? "this expert"} here`;
  }
  if (opts.isInFolder)
    return opts.hasFolders
      ? "No files directly in this folder"
      : "This folder is empty";
  if (opts.hasFolders) return "No files at the root yet";
  return "No files yet";
}

export interface EmptyStateContent {
  title: string;
  description: string;
  showUpload: boolean;
  uploadFolderId: string | null;
  chatHref: string | null;
  chatLabel: string;
}

export function getEmptyState(opts: {
  hasSearchTerm: boolean;
  isInFolder: boolean;
  hasFolders: boolean;
  folderId: string | null;
  expert: { id: string; name: string | null } | null;
}): EmptyStateContent {
  const title = getEmptyMessage({
    hasSearchTerm: opts.hasSearchTerm,
    isInFolder: opts.isInFolder,
    hasFolders: opts.hasFolders,
    hasExpertFilter: opts.expert !== null,
    expertName: opts.expert?.name,
  });
  const base: EmptyStateContent = {
    title,
    description: "",
    showUpload: false,
    uploadFolderId: opts.folderId,
    chatHref: null,
    chatLabel: "Start a task",
  };
  if (opts.hasSearchTerm) {
    return {
      ...base,
      description: "Try another name, or clear the search to see everything.",
    };
  }
  if (opts.expert) {
    const name = opts.expert.name;
    return {
      ...base,
      description: `Files ${name ?? "this expert"} creates while working on a task will show up here.`,
      chatHref: name
        ? `/copilot?expertId=${encodeURIComponent(opts.expert.id)}`
        : null,
      chatLabel: name ? `Chat with ${name}` : base.chatLabel,
    };
  }
  if (opts.isInFolder) {
    return {
      ...base,
      description: "Upload a file here, or drag one in from the list.",
      showUpload: true,
    };
  }
  if (opts.hasFolders) {
    return {
      ...base,
      description: "Your files live inside the folders above.",
    };
  }
  return {
    ...base,
    description:
      "Files your team generates and files you upload will show up here.",
    showUpload: true,
    chatHref: "/copilot",
  };
}

/**
 * Refetches everything a file deletion touches: the listing, the folder rows
 * (which show file counts) and the storage footer.
 */
export function invalidateWorkspaceFileQueries(queryClient: QueryClient) {
  queryClient.invalidateQueries({ queryKey: ARTIFACTS_LIST_QUERY_KEY });
  queryClient.invalidateQueries({
    queryKey: getListWorkspaceFoldersQueryKey(),
  });
  queryClient.invalidateQueries({
    queryKey: getGetWorkspaceStorageUsageQueryKey(),
  });
}
