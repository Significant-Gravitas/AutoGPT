import type { ExpertTaskFile } from "@/app/api/__generated__/models/expertTaskFile";
import type { PointerKind } from "../../asks";

function finishedLead(name: string) {
  return `${name} finished `;
}

const LEADS: Record<PointerKind, (name: string) => string> = {
  approval: (name) => `${name} needs your OK on `,
  offer: finishedLead,
  finished: finishedLead,
  working: (name) => `${name} is working on `,
  stuck: (name) => `${name} is stuck on `,
};

/** The words before the quoted title: "Max is stuck on ". */
export function pointerLead(kind: PointerKind, name: string) {
  return LEADS[kind](name);
}

/** A title as the pointer quotes it, without a closing full stop of its
 *  own: the sentence's stop goes after the quote, as on Home and in Otto's
 *  email. */
export function bareTitle(title: string) {
  return title.trimEnd().replace(/\.+$/, "");
}

/** What a finished task left: " report.md is ready." for one file,
 *  " 3 files are ready." for more, nothing for none. */
export function filesReady(files: ExpertTaskFile[]) {
  if (files.length === 0) return "";
  if (files.length === 1) return ` ${files[0].name} is ready.`;
  return ` ${files.length} files are ready.`;
}
