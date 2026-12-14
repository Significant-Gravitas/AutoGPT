import { cn } from "@/lib/utils";
import { useDialogCtx } from "../useDialogCtx";

// While the dialog eases to a new height the footer rides its bottom edge,
// over content that edge has not reached yet.
const RIDING =
  "group-data-[resizing]/dialog:relative group-data-[resizing]/dialog:z-raised group-data-[resizing]/dialog:bg-surface";

interface Props {
  children: React.ReactNode;
  testId?: string;
  className?: string;
  style?: React.CSSProperties;
}

export function BaseFooter({
  children,
  testId = "modal-footer",
  className,
  style,
}: Props) {
  const ctx = useDialogCtx();

  return ctx.isLargeScreen ? (
    <div
      data-slot="dialog-footer"
      className={cn("flex justify-end gap-4 pt-6", RIDING, className)}
      data-testid={testId}
      style={style}
    >
      {children}
    </div>
  ) : (
    <div
      data-slot="drawer-footer"
      className={cn(
        "flex w-full items-end justify-end gap-4 pt-6",
        RIDING,
        className,
      )}
      data-testid={testId}
    >
      {children}
    </div>
  );
}
