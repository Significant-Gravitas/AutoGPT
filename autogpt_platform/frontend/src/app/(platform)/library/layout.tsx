import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Library – AutoGPT Platform" };

interface Props {
  children: ReactNode;
}

export default function LibraryLayout({ children }: Props) {
  return children;
}
