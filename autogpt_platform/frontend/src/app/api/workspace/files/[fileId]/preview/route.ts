import {
  buildSafeWorkspaceDownloadHeaders,
  isWorkspaceFileId,
  relayWorkspaceDownload,
  workspaceDownloadRefusal,
} from "@/app/api/proxy/[...path]/route.helpers";
import { getServerAuthToken } from "@/lib/auth/server/getServerAuthToken";
import { environment } from "@/services/environment";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";

/** A file's thumbnail for an `<img>`, whose request can't say in a header
 * which organization and team the file is in: they come in the query. */
export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ fileId: string }> },
) {
  const { fileId } = await params;
  if (!isWorkspaceFileId(fileId)) {
    return workspaceDownloadRefusal("Not a file ID", 400);
  }
  const backendUrl = new URL(
    `/api/workspace/files/${encodeURIComponent(fileId)}/preview`,
    environment.getAGPTServerBaseUrl(),
  );
  const { searchParams } = request.nextUrl;
  const width = searchParams.get("w");
  if (width) backendUrl.searchParams.set("w", width);

  const headers = new Headers();
  const token = await getServerAuthToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const organizationId = searchParams.get("organizationId");
  const teamId = searchParams.get("teamId");
  if (organizationId) headers.set(ORG_HEADER_NAME, organizationId);
  if (teamId !== null) headers.set(TEAM_HEADER_NAME, teamId);

  const response = await fetch(backendUrl, { headers });
  if (!response.ok) return await relayWorkspaceDownload(response);
  const body = await response.arrayBuffer();
  const relayed = buildSafeWorkspaceDownloadHeaders(
    response.headers.get("Content-Type"),
    response.headers.get("Content-Disposition"),
    body.byteLength,
  );
  return new NextResponse(body, {
    headers: {
      ...relayed,
      // The backend lets the person's own browser keep a thumbnail.
      "Cache-Control":
        response.headers.get("Cache-Control") ?? relayed["Cache-Control"],
    },
  });
}
