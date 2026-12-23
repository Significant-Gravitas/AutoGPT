import { PreviewsOnOwnPage } from "@/components/contextual/SandboxedHtmlFrame/PreviewsOnOwnPage";
import { KnownPicturesOnly } from "@/components/molecules/ExpertAvatar/KnownPicturesOnly";
import type { Metadata } from "next";
import { LeaveByPageLoad } from "./components/LeaveByPageLoad";

// Every shared page stays out of search results. Each kind of share names
// itself, in its tab and link preview, from a layout beside its page.
export const metadata: Metadata = {
  robots: "noindex, nofollow",
  // The address holds the share token, and what a page loads can read where it
  // was loaded from, an HTML preview's own scripts included.
  referrer: "strict-origin",
};

// Limits experts' pictures to ones kept here.  Brand chrome lives in ``./components/ShareHeader``
// which both share pages import — consistency comes from the shared
// component, not from this file.  Pages own their own viewport/scroll
// behaviour so the chat viewer can be full-bleed while the execution
// viewer scrolls inside its own container.
export default function ShareLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <KnownPicturesOnly>
      <LeaveByPageLoad />
      <PreviewsOnOwnPage>{children}</PreviewsOnOwnPage>
    </KnownPicturesOnly>
  );
}
