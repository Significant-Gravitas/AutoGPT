import { NextResponse } from "next/server";
import { environment } from "@/services/environment";

// Asked of the backend each time: one image is built once and told its
// addresses later.
export const dynamic = "force-dynamic";

const BACKEND_TIMEOUT_MS = 5_000;

// AutoGPT's client ID at an MCP server that reads client metadata documents
// is this route's URL. The backend writes the document from the same address
// it builds that client ID and the sign-in's redirect URI from, so they always
// agree; this route serves it on the frontend's origin, where the ID points.
// Authorization servers fetch it with no session, so no sign-in is asked for,
// and nothing of the request reaches the backend. Where the backend has no
// document, as on a plain-http deployment, this answers 404.
export async function GET() {
  const answer = await fetch(
    `${environment.getAGPTServerBaseUrl()}/api/mcp/oauth/client-metadata`,
    { cache: "no-store", signal: AbortSignal.timeout(BACKEND_TIMEOUT_MS) },
  ).catch(() => null);
  const metadata = answer?.ok ? await answer.json().catch(() => null) : null;
  if (!metadata)
    return new NextResponse(null, {
      status: answer?.status === 404 ? 404 : 503,
      headers: { "Cache-Control": "no-store" },
    });
  return NextResponse.json(metadata, {
    headers: { "Cache-Control": "public, max-age=300, s-maxage=300" },
  });
}
