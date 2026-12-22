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
