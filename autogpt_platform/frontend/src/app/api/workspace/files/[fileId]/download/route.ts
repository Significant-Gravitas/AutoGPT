import {
  buildSafeWorkspaceDownloadHeaders,
  fetchWorkspaceDownloadOnce,
} from "@/app/api/proxy/[...path]/route.helpers";
import { getServerAuthToken } from "@/lib/auth/server/getServerAuthToken";
import { environment } from "@/services/environment";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ fileId: string }> },
) {
  const { fileId } = await params;
  const token = await getServerAuthToken();
  const backendUrl = new URL(
    `/api/workspace/files/${encodeURIComponent(fileId)}/download`,
    environment.getAGPTServerBaseUrl(),
  );
  const headers = new Headers({
    Accept: request.headers.get("accept") ?? "*/*",
  });
  if (token) headers.set("Authorization", `Bearer ${token}`);

  const organizationId = request.nextUrl.searchParams.get("organizationId");
  const teamId = request.nextUrl.searchParams.get("teamId");
  if (organizationId) headers.set(ORG_HEADER_NAME, organizationId);
  if (teamId !== null) headers.set(TEAM_HEADER_NAME, teamId);

  // Served as the proxy serves a workspace download: the backend's redirect
  // followed by hand, and the file always sent as a download.
  const response = await fetchWorkspaceDownloadOnce(
    backendUrl.toString(),
    headers,
  );
  const body = await response.arrayBuffer();

  return new NextResponse(body, {
    status: response.status,
    statusText: response.statusText,
    headers: buildSafeWorkspaceDownloadHeaders(
      response.headers.get("content-type"),
      response.headers.get("content-disposition"),
      body.byteLength,
    ),
  });
}
