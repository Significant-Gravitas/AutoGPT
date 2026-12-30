import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Account – AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function SettingsAccountLayout({ children }: Props) {
  return children;
}
