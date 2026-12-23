import { PREVIEW_PAGE, PREVIEW_POLICY } from "@/lib/share/preview-page";

export function GET() {
  return new Response(PREVIEW_PAGE, {
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Content-Security-Policy": PREVIEW_POLICY,
      // The same for every preview. A cached copy keeps its policy.
      "Cache-Control": "public, max-age=3600",
      "X-Robots-Tag": "noindex",
    },
  });
}
