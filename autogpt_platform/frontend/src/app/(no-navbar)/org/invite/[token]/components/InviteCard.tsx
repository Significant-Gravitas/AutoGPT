import type { ReactNode } from "react";

import { AutoGPTLogo } from "@/components/atoms/AutoGPTLogo/AutoGPTLogo";
import { Card } from "@/components/atoms/Card/Card";
import { Text } from "@/components/atoms/Text/Text";
import { CookieSettingsLink } from "@/components/molecules/CookieSettingsLink/CookieSettingsLink";
import { cn } from "@/lib/utils";

interface Props {
  children: ReactNode;
  /** A form reads better in a narrower card. */
  isNarrow?: boolean;
}

/** The bare page an invitation opens: the logo and one card. */
export function InviteCard({ children, isNarrow = false }: Props) {
  return (
    <main className="flex min-h-svh w-full flex-col items-center justify-center bg-canvas px-4 py-6 md:py-8">
      <AutoGPTLogo className="mb-4 h-auto w-24 shrink-0 md:mb-6 md:w-28" />
      <Card
        size="page"
        className={cn("w-full", isNarrow ? "max-w-[28rem]" : "max-w-[30rem]")}
      >
        <div className="flex flex-col gap-5">{children}</div>
      </Card>
      <CookieSettingsLink className="mt-4 md:mt-6" />
    </main>
  );
}

interface HeadingProps {
  title: ReactNode;
  children?: ReactNode;
}

export function InviteHeading({ title, children }: HeadingProps) {
  return (
    <div className="flex flex-col gap-2">
      <Text variant="h3" as="h1" className="break-words">
        {title}
      </Text>
      {children ? (
        <Text variant="body" tone="secondary" className="break-words">
          {children}
        </Text>
      ) : null}
    </div>
  );
}
