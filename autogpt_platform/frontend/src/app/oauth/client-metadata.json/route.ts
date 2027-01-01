import { NextResponse } from "next/server";
import { getAuthBaseURL } from "@/lib/auth/base-url";
import { clientMetadataDocument } from "./helpers";

// Read from this deployment's settings when it is asked for, never when the
// frontend is built: one image is built once and told its address later.
export const dynamic = "force-dynamic";

// Authorization servers fetch it with no session, so it asks for no sign-in,
// and it takes nothing from the request: the document says who AutoGPT is,
// whoever asks.
export function GET() {
  return NextResponse.json(clientMetadataDocument(getAuthBaseURL()), {
    headers: { "Cache-Control": "public, max-age=300" },
  });
}
