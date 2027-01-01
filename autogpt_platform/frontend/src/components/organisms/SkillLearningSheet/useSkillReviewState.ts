import { useRef, useState } from "react";

export type SheetView = "summary" | "changes" | "sources" | "history";

export interface SkillEditDraft {
  body: string;
  description: string;
  triggers: string[];
  keepAutoImprove: boolean;
  baseVersionId: string | null;
}

export interface SkillReviewState {
  view: SheetView;
  selectedVersionId: string | null;
  editor: SkillEditDraft | null;
  decisions: Record<string, string>;
}

export type UpdateSkillReview = (
  update:
    | Partial<SkillReviewState>
    | ((previous: SkillReviewState) => Partial<SkillReviewState>),
) => void;

type Shown = Pick<SkillReviewState, "view" | "selectedVersionId">;
type Unsaved = Pick<SkillReviewState, "editor" | "decisions">;

interface Records {
  shown: Record<string, Shown>;
  // By skill, not by the version it was opened at: what is typed and not saved is
  // there however the skill is opened again.
  unsaved: Record<string, Unsaved>;
}

export function useSkillReviewState(
  expertId: string | null,
  skillName: string | null,
  initialVersionId: string | null,
) {
  const [records, setRecords] = useState<Records>({ shown: {}, unsaved: {} });
  const scrollPositions = useRef(new Map<string, number>());
  const skillKey = JSON.stringify([expertId, skillName]);
  const key = JSON.stringify([expertId, skillName, initialVersionId]);

  function read({ shown, unsaved }: Records): SkillReviewState {
    return {
      ...(shown[key] ?? {
        view: "summary",
        selectedVersionId: initialVersionId,
      }),
      ...(unsaved[skillKey] ?? { editor: null, decisions: {} }),
    };
  }

  const state = read(records);

  function update(change: Parameters<UpdateSkillReview>[0]) {
    setRecords((previous) => {
      const current = read(previous);
      const patch = typeof change === "function" ? change(current) : change;
      const { view, selectedVersionId, editor, decisions } = {
        ...current,
        ...patch,
      };
      return {
        shown: { ...previous.shown, [key]: { view, selectedVersionId } },
        unsaved: { ...previous.unsaved, [skillKey]: { editor, decisions } },
      };
    });
  }

  function restoreScroll(element: HTMLDivElement | null) {
    if (element) element.scrollTop = scrollPositions.current.get(key) ?? 0;
  }

  function rememberScroll(top: number) {
    scrollPositions.current.set(key, top);
  }

  return { state, update, restoreScroll, rememberScroll };
}
