import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

interface Props {
  isOpen: boolean;
  onClose: () => void;
  picture?: ReactNode;
  title: string;
  detail?: string;
  children: ReactNode;
}

// From the right on a computer, from the bottom on a phone.
export function SidePanel({
  isOpen,
  onClose,
  picture,
  title,
  detail,
  children,
}: Props) {
  const isLarge = isLargeScreen(useBreakpoint());
  const content = <div className="flex flex-col gap-5">{children}</div>;

  if (!isLarge)
    return (
      <Dialog
        title={
          <span className="flex items-center gap-3 pr-2 text-left">
            {picture}
            <span className="flex min-w-0 flex-col gap-0.5">
              <Text variant="h5" as="span" className="break-words">
                {title}
              </Text>
              {detail ? (
                <Text
                  variant="small"
                  as="span"
                  tone="muted"
                  className="break-all"
                >
                  {detail}
                </Text>
              ) : null}
            </span>
          </span>
        }
        controlled={{
          isOpen,
          set: (open) => {
            if (!open) onClose();
          },
        }}
      >
        <Dialog.Content>{content}</Dialog.Content>
      </Dialog>
    );

  return (
    <Sheet open={isOpen} onOpenChange={(open) => !open && onClose()}>
      <SheetContent className="w-full overflow-y-auto sm:max-w-md">
        <div className="flex items-center gap-3 pr-8 pb-5">
          {picture}
          <div className="flex min-w-0 flex-col gap-0.5">
            <SheetTitle asChild>
              <Text variant="h5" as="h2" className="break-words">
                {title}
              </Text>
            </SheetTitle>
            {detail ? (
              <SheetDescription asChild>
                <Text variant="small" tone="muted" className="break-all">
                  {detail}
                </Text>
              </SheetDescription>
            ) : null}
          </div>
        </div>
        {content}
      </SheetContent>
    </Sheet>
  );
}
