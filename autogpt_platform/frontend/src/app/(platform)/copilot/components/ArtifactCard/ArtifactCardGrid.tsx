"use client";

import type { ArtifactRef } from "../../store";
import { ArtifactCard } from "./ArtifactCard";

interface Props {
  artifacts: ArtifactRef[];
  readOnly?: boolean;
}

/** The files a message produced, two to a row. */
export function ArtifactCardGrid({ artifacts, readOnly }: Props) {
  return (
    <div className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
      {artifacts.map((artifact) => (
        <ArtifactCard key={artifact.id} artifact={artifact} readOnly={readOnly} />
      ))}
    </div>
  );
}
