import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

// The parts of a side-panel illustration: a small picture of the panel as it
// looks once it has content, on a quiet grey ground, with colour only on the marks that mean something. Real words only on what
// the picture is about; bars stand in for the rest.

interface StageProps {
  children: ReactNode;
}

/** The picture's ground: it clips whatever runs off its edge. */
export function ArtStage({ children }: StageProps) {
  return (
    <div
      aria-hidden
      className="relative mb-6 h-44 w-full max-w-[18rem] overflow-hidden rounded-2xl bg-surface-hover text-left"
    >
      {children}
    </div>
  );
}

interface BarProps {
  /** Width, and height when it is not a line of text. */
  className?: string;
  /** Darker for a name, lighter for a detail. */
  strong?: boolean;
}

/** A line of text the picture does not need to spell out. */
export function ArtBar({ className, strong }: BarProps) {
  return (
    <span
      className={cn(
        "block h-1.5 shrink-0 rounded-pill",
        strong ? "bg-surface-active" : "bg-surface-hover",
        className,
      )}
    />
  );
}
