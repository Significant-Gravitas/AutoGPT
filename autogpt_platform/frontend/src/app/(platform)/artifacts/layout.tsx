import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Files – AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function ArtifactsLayout({ children }: Props) {
  return children;
}
