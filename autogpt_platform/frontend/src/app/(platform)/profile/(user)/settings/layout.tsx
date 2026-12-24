import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Settings – AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function ProfileSettingsLayout({ children }: Props) {
  return children;
}
