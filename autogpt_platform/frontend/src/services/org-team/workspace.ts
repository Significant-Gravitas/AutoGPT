// For what the browser loads itself (an `<img>`, an `<a>`), which can't send
// the organization in a header.
export function getWorkspacePreviewHref(
  file: {
    id: string;
    organization_id?: string | null;
    team_id?: string | null;
  },
  width: number,
) {
  const params = new URLSearchParams({ w: String(width) });
  if (file.organization_id) params.set("organizationId", file.organization_id);
  if (file.team_id) params.set("teamId", file.team_id);
  return `/api/workspace/files/${encodeURIComponent(file.id)}/preview?${params.toString()}`;
}

export function getWorkspaceDownloadHref(
  fileId: string,
  organizationId: string | null,
  teamId: string | null,
) {
  // Each only with a value, as the download route forwards them.
  const params = new URLSearchParams();
  if (organizationId) params.set("organizationId", organizationId);
  if (teamId) params.set("teamId", teamId);
  const query = params.toString();
  return `/api/workspace/files/${encodeURIComponent(fileId)}/download${query ? `?${query}` : ""}`;
}
