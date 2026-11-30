import {
  getCurrentUser,
  refreshSession,
  validateSession,
} from "@/lib/auth/server/session-checks";
import { REVISION_HEADER } from "@/lib/auth/session-checks";
import { environment } from "@/services/environment";
import { NextResponse, type NextRequest } from "next/server";

// The auth store's session checks (lib/auth/session-checks.ts), answered by
// lib/auth/server/session-checks.ts. Every response names the build that gave
// it, so a tab left open across a deploy can tell.

export const dynamic = "force-dynamic";

interface Context {
  params: Promise<{ check: string }>;
}

export async function POST(request: NextRequest, { params }: Context) {
  const { check } = await params;
  const headers = {
    "Cache-Control": "no-store",
    [REVISION_HEADER]: environment.getRevision(),
  };
  const answer = await answerCheck(check, request);
  if (!answer) {
    return NextResponse.json(
      { error: "Unknown session check" },
      { status: 404, headers },
    );
  }
  return NextResponse.json(answer, { headers });
}

async function answerCheck(check: string, request: NextRequest) {
  switch (check) {
    case "current-user":
      return await getCurrentUser();
    case "validate":
      return await validateSession(await readPath(request));
    case "refresh":
      return await refreshSession();
    default:
      return null;
  }
}

async function readPath(request: NextRequest): Promise<unknown> {
  try {
    const body: unknown = await request.json();
    return typeof body === "object" && body !== null && "path" in body
      ? body.path
      : undefined;
  } catch {
    return undefined;
  }
}
