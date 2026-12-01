import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "Creator dashboard – AutoGPT Platform",
};

interface Props {
  children: ReactNode;
}

export default function SettingsCreatorDashboardLayout({ children }: Props) {
  return children;
}
