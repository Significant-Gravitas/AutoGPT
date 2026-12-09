import type { ComponentProps } from "react";
import { ArtifactContent } from "./ArtifactContent";

export function ArtifactPreview(props: ComponentProps<typeof ArtifactContent>) {
  return (
    <div className="flex min-h-0 flex-1 bg-surface-hover/70 p-2">
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden rounded-lg border border-border-base bg-surface shadow-sm">
        <ArtifactContent {...props} />
      </div>
    </div>
  );
}
