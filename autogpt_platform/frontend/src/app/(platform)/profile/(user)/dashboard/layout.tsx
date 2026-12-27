import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "Creator Dashboard – AutoGPT Platform",
};

interface Props {
  children: ReactNode;
}

export default function CreatorDashboardLayout({ children }: Props) {
  return children;
}
