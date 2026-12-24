import { installScriptOfThisDeployment } from "./helpers";

// Read from this deployment's settings when it is asked for, never when the
// frontend is built: one image is built once and told its address later.
export const dynamic = "force-dynamic";

// `curl -fsSL <this AutoGPT>/install.sh | sh`: the one command that sets up
// a Mac or a Linux computer. It is fetched from a computer that has no
// session here, so no sign-in is asked for (src/lib/auth/helpers.ts), and
// it takes nothing from the request: see installScriptOfThisDeployment.
export function GET() {
  return new Response(installScriptOfThisDeployment(), {
    headers: {
      "Content-Type": "application/x-sh",
      // What it says changes with the deployment's settings, and a stored
      // copy would go on naming the old ones.
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
}
