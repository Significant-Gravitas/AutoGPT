import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Scheduled – AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function FollowupsLayout({ children }: Props) {
  return children;
}
