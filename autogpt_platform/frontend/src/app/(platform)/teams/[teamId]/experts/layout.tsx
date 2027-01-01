import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function TeamExpertLayout({ children }: Props) {
  return children;
}
