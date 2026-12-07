import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Skills – AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function SkillsLayout({ children }: Props) {
  return children;
}
