import {
  fetchWorkspaceDownloadWithRetry,
  isWorkspaceFileId,
  relayWorkspaceDownload,
  workspaceDownloadRefusal,
} from "@/app/api/proxy/[...path]/route.helpers";
import { getServerAuthToken } from "@/lib/auth/server/getServerAuthToken";
import { environment } from "@/services/environment";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { NextRequest } from "next/server";

export const dynamic = "force-dynamic";

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ fileId: string }> },
) {
  const { fileId } = await params;
  if (!isWorkspaceFileId(fileId)) {
    return workspaceDownloadRefusal("Not a file ID", 400);
  }
  const token = await getServerAuthToken();
  // Appended, so a backend served under a path keeps it.
  const backendUrl = `${environment.getAGPTServerBaseUrl()}/api/workspace/files/${encodeURIComponent(fileId)}/download`;
  const headers = new Headers({
    Accept: request.headers.get("accept") ?? "*/*",
  });
  if (token) headers.set("Authorization", `Bearer ${token}`);

  // Each is sent only with a value: an empty one names no scope, as the
  // backend reads it.
  const organizationId = request.nextUrl.searchParams.get("organizationId");
  const teamId = request.nextUrl.searchParams.get("teamId");
  if (organizationId) headers.set(ORG_HEADER_NAME, organizationId);
  if (teamId) headers.set(TEAM_HEADER_NAME, teamId);

  // Served as the proxy serves a workspace download: the backend's redirect
  // followed by hand, a passing failure tried again, and the answer relayed
  // by the same rules (`relayWorkspaceDownload`).
  const response = await fetchWorkspaceDownloadWithRetry(
    backendUrl,
    headers,
    2,
    500,
  );
  return await relayWorkspaceDownload(response);
}
