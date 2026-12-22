import {
  isWorkspaceFileId,
  relayWorkspaceDownload,
  workspaceDownloadRefusal,
} from "@/app/api/proxy/[...path]/route.helpers";
import { authTokenUnavailableResponse } from "@/lib/auth/server/authTokenUnavailableResponse";
import { getServerAuthToken } from "@/lib/auth/server/getServerAuthToken";
import { AuthTokenUnavailableError } from "@/lib/autogpt-server-api/helpers";
import { environment } from "@/services/environment";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { NextRequest } from "next/server";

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
  // Appended, so a backend served under a path keeps it.
  const backendUrl = new URL(
    `${environment.getAGPTServerBaseUrl()}/api/workspace/files/${encodeURIComponent(fileId)}/preview`,
  );
  const { searchParams } = request.nextUrl;
  const width = searchParams.get("w");
  if (width) backendUrl.searchParams.set("w", width);

  const headers = new Headers();
  const organizationId = searchParams.get("organizationId");
  const teamId = searchParams.get("teamId");

  // Relayed as a download is, and like it never stored: the link doesn't name
  // the account, so a stored one could show to whoever signs in next.
  try {
    if (organizationId) headers.set(ORG_HEADER_NAME, organizationId);
    if (teamId) headers.set(TEAM_HEADER_NAME, teamId);
    const token = await getServerAuthToken();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    return await relayWorkspaceDownload(await fetch(backendUrl, { headers }));
  } catch (error) {
    if (error instanceof AuthTokenUnavailableError) {
      return authTokenUnavailableResponse(error);
    }
    console.error("Could not load a file preview:", error);
    return workspaceDownloadRefusal("The preview couldn't be loaded", 502);
  }
}
