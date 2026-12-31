import type { Metadata } from "next";
import type { ReactNode } from "react";

// The page names its tab (OrganizationTabTitle).
export const metadata: Metadata = { title: null };

interface Props {
  children: ReactNode;
}

export default function TeamExpertLayout({ children }: Props) {
  return children;
}
