import type { Metadata } from "next";
import type { ReactNode } from "react";
import { buildPageMetadata } from "@/lib/metadata";

export const metadata: Metadata = buildPageMetadata({
  title: "Shared Workflow Run - AutoGPT",
  description: "View shared workflow run results",
});

interface Props {
  children: ReactNode;
}

export default function SharedRunLayout({ children }: Props) {
  return children;
}
