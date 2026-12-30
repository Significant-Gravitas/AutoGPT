import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Spend – AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function SettingsSpendLayout({ children }: Props) {
  return children;
}
