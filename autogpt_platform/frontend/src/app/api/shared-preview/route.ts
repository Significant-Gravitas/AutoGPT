import { PREVIEW_PAGE, PREVIEW_POLICY } from "@/lib/share/preview-page";

export function GET() {
  return new Response(PREVIEW_PAGE, {
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Content-Security-Policy": PREVIEW_POLICY,
      "X-Robots-Tag": "noindex",
    },
  });
}
