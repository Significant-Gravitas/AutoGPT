import type { HomeTaskPreviewSection } from "../../types";
import { PaneNote, PreviewPaper } from "./PreviewPaper";

interface Props {
  sections: HomeTaskPreviewSection[];
  note?: string;
}

/** A single preview: the email or the draft the ask is about. */
export function PreviewPane({ sections, note }: Props) {
  return (
    <div className="flex flex-col">
      <div className="flex flex-col gap-4">
        {sections.map((section, index) => (
          <PreviewPaper key={index} section={section} />
        ))}
      </div>
      <PaneNote>{note}</PaneNote>
    </div>
  );
}
