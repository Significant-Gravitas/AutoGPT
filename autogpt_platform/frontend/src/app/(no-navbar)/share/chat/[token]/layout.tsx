import type { Metadata } from "next";
import type { ReactNode } from "react";
import { buildPageMetadata } from "@/lib/metadata";

// The chat's own title would need a server read of the share; the page reads
// it in the browser, so the tab and link preview name the kind of share.
export const metadata: Metadata = buildPageMetadata({
  title: "Shared Chat - AutoGPT",
  description: "View shared chat conversation",
});

interface Props {
  children: ReactNode;
}

export default function SharedChatLayout({ children }: Props) {
  return children;
}
