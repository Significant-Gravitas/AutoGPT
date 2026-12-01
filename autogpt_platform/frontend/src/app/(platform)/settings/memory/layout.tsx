import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Memory – AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function SettingsMemoryLayout({ children }: Props) {
  return children;
}
