import Link from "next/link";
import type { ReactNode } from "react";

interface Props {
  href: string;
  children: ReactNode;
}

export function InlineLink({ href, children }: Props) {
  return (
    <Link
      href={href}
      className="rounded-sm font-medium text-foreground-base underline underline-offset-2 focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
    >
      {children}
    </Link>
  );
}
