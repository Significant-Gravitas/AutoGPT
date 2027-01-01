import { getGetSkillLearningDetailQueryKey } from "@/app/api/__generated__/endpoints/skill-learning/skill-learning";
import {
  useDecideSkillLearningProposal,
  useEditLearnedSkill,
  useExcludeSkillLearningSource,
  useReportSkillOutcome,
  useRestoreLearnedSkillVersion,
  useUpdateSkillLearningPolicy,
} from "@/services/skill-learning/scoped-mutations";
import { useGetSkillLearningDetail } from "@/services/skill-learning/scoped-queries";
import { getListCopilotSkillsQueryKey } from "@/app/api/__generated__/endpoints/skills/skills";
import { DecisionRequestAction } from "@/app/api/__generated__/models/decisionRequestAction";
import type { EditSkillRequest } from "@/app/api/__generated__/models/editSkillRequest";
import { LearningActionResult } from "@/app/api/__generated__/models/learningActionResult";
import { OutcomeReportRequestOutcome } from "@/app/api/__generated__/models/outcomeReportRequestOutcome";
import { SkillPolicyRequest } from "@/app/api/__generated__/models/skillPolicyRequest";
import { okData } from "@/app/api/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useRef } from "react";
import { SkillVersionSummary } from "@/app/api/__generated__/models/skillVersionSummary";
import { stripFrontmatter } from "@/services/skill-learning/helpers";
import {
  SkillEditDraft,
  SkillReviewState,
  UpdateSkillReview,
} from "./useSkillReviewState";

interface Args {
  expertId: string | null;
  skillName: string;
  state: SkillReviewState;
  update: UpdateSkillReview;
  onChanged: () => void;
}

/** Whether the draft is still what was sent. The drawer can be closed and opened
 *  again while it is being saved, and typed in. */
function isSame(draft: SkillEditDraft, sent: EditSkillRequest) {
  return (
    draft.body === sent.body &&
    draft.description === sent.description &&
    draft.keepAutoImprove === sent.keep_auto_improve &&
    JSON.stringify(draft.triggers) === JSON.stringify(sent.triggers)
  );
}

const SETTLED_STATUSES = new Set(["applied", "recorded"]);

/**
 * Personal scope omits ``expert_id`` entirely; an empty id is never sent.
 */
export function scopeParams(expertId: string | null) {
  return expertId ? { expert_id: expertId } : undefined;
}

export function useSkillLearningSheet({
  expertId,
  skillName,
  state,
  update,
  onChanged,
}: Args) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const { view, selectedVersionId, editor } = state;

  function updateEditor(patch: Partial<SkillEditDraft>) {
    update((previous) => ({
      editor: previous.editor ? { ...previous.editor, ...patch } : null,
    }));
  }

  const params = scopeParams(expertId);
  const detailParams = selectedVersionId
    ? { ...params, version_id: selectedVersionId }
    : params;
  const detailQuery = useGetSkillLearningDetail(skillName, detailParams, {
    query: { select: (res) => okData(res) ?? null },
  });
  const detail = detailQuery.data ?? null;
  const previousDecision = Object.entries(state.decisions)
    .reverse()
    .find(([id, body]) => id !== detail?.open_decision?.id && body.trim());
  const selectedVersion = selectedVersionId
    ? ((detail?.versions ?? []).find(
        (version) => version.id === selectedVersionId,
      ) ?? null)
    : (detail?.current_version ?? null);

  function refresh() {
    queryClient.invalidateQueries({
      queryKey: getGetSkillLearningDetailQueryKey(skillName),
    });
    queryClient.invalidateQueries({
      queryKey: getListCopilotSkillsQueryKey(params),
    });
    onChanged();
  }

  /** A 200 envelope can still carry a domain rejection (blocked content,
   *  conflict, stale eligibility). Only a settled outcome clears drafts. */
  function report(result: LearningActionResult, successTitle: string) {
    const settled = SETTLED_STATUSES.has(result.status);
    if (settled) {
      toast({ title: successTitle, variant: "success" });
    } else {
      toast({
        title: result.status_label,
        description: result.reason || "Your draft was kept; adjust and retry.",
        variant: "destructive",
      });
    }
    refresh();
    return settled;
  }

  function fail(title: string) {
    return (error: unknown) =>
      toast({
        title,
        description: error instanceof ApiError ? error.message : undefined,
        variant: "destructive",
      });
  }

  const policy = useUpdateSkillLearningPolicy({
    mutation: {
      onSuccess: refresh,
      onError: fail("Could not update the skill"),
    },
  });
  const restore = useRestoreLearnedSkillVersion({
    mutation: {
      onSuccess: (res) => {
        const data = okData(res);
        if (data) report(data, "Version restored for future use");
      },
      onError: fail("Could not restore that version"),
    },
  });
  // Two of the three decisions send no text, so what stood there is kept to tell it
  // from what is typed while one is still on its way.
  const draftsWhenDecided = useRef(new Map<string, string | undefined>());
  const decide = useDecideSkillLearningProposal({
    mutation: {
      onSuccess: (res, variables) => {
        const data = okData(res);
        if (data && report(data, "Decision recorded")) {
          const { versionId } = variables;
          // Read now: the update below may run after `onSettled`.
          const decided = draftsWhenDecided.current.get(versionId);
          update(({ decisions }) =>
            decisions[versionId] === decided
              ? { decisions: { ...decisions, [versionId]: "" } }
              : {},
          );
        }
      },
      onError: fail("Could not record the decision"),
      onSettled: (_res, _error, { versionId }) => {
        draftsWhenDecided.current.delete(versionId);
      },
    },
  });
  const outcome = useReportSkillOutcome({
    mutation: {
      onSuccess: () => {
        toast({ title: "Outcome recorded as evidence for a later review" });
        refresh();
      },
      onError: fail("Could not record the outcome"),
    },
  });
  const edit = useEditLearnedSkill({
    mutation: {
      onSuccess: (res, variables) => {
        const data = okData(res);
        if (data && report(data, "Edit applied")) {
          update(({ editor }) =>
            editor && !isSame(editor, variables.data)
              ? {}
              : { editor: null, selectedVersionId: null },
          );
        }
      },
      onError: fail("Edit blocked"),
    },
  });
  const exclude = useExcludeSkillLearningSource({
    mutation: {
      onSuccess: () => {
        toast({ title: "Source excluded from learning" });
        refresh();
      },
      onError: fail("Could not exclude that source"),
    },
  });

  return {
    view,
    setView: (next: SkillReviewState["view"]) => update({ view: next }),
    detail,
    isLoading: detailQuery.isLoading,
    isError:
      detailQuery.isError ||
      Boolean(selectedVersionId && detail && !selectedVersion),
    refetch: detailQuery.refetch,
    selectedVersion,
    selectVersion: (id: string) => update({ selectedVersionId: id }),
    editor,
    updateEditor,
    startEdit: (version: SkillVersionSummary) => {
      update({
        editor: {
          baseVersionId: version.id,
          body: stripFrontmatter(version.body ?? ""),
          description: version.description,
          triggers: version.triggers ?? [],
          keepAutoImprove: false,
        },
      });
    },
    cancelEdit: () => update({ editor: null }),
    reviewCurrent: () => {
      if (detail?.current_version)
        updateEditor({
          baseVersionId: detail.current_version.id,
          triggers: detail.current_version.triggers ?? [],
        });
    },
    decisionDraft: state.decisions[detail?.open_decision?.id ?? ""] ?? "",
    hasPreviousDecisionDraft: Boolean(previousDecision),
    recoverDecisionDraft: () => {
      const currentId = detail?.open_decision?.id;
      if (!currentId || !previousDecision) return;
      const [previousId, body] = previousDecision;
      update((previous) => ({
        decisions: {
          ...previous.decisions,
          [previousId]: "",
          [currentId]: body,
        },
      }));
    },
    setDecisionDraft: (body: string) => {
      const id = detail?.open_decision?.id;
      if (id)
        update((previous) => ({
          decisions: { ...previous.decisions, [id]: body },
        }));
    },
    isBusy:
      policy.isPending ||
      restore.isPending ||
      decide.isPending ||
      outcome.isPending ||
      edit.isPending ||
      exclude.isPending,
    updatePolicy: (data: SkillPolicyRequest) =>
      policy.mutate({ name: skillName, data, params }),
    restoreVersion: (versionId: string) =>
      restore.mutate({
        name: skillName,
        data: { version_id: versionId },
        params,
      }),
    decideProposal: (versionId: string, action: DecisionRequestAction) => {
      const draft = state.decisions[versionId];
      draftsWhenDecided.current.set(versionId, draft);
      decide.mutate({
        name: skillName,
        versionId,
        data: {
          action,
          edited_body: action === "apply_edited" ? (draft ?? null) : null,
        },
        params,
      });
    },
    reportOutcome: (versionId: string, result: OutcomeReportRequestOutcome) =>
      outcome.mutate({
        name: skillName,
        data: { version_id: versionId, outcome: result, detail: "" },
        params,
      }),
    saveEdit: () => {
      if (!editor) return;
      edit.mutate({
        name: skillName,
        data: {
          body: editor.body,
          description: editor.description,
          triggers: editor.triggers,
          keep_auto_improve: editor.keepAutoImprove,
          allowed_pattern_classes: [],
          expected_version_id: editor.baseVersionId,
        },
        params,
      });
    },
    excludeSource: (sourceKind: string, sourceRef: string) =>
      exclude.mutate({ sourceKind, sourceRef }),
  };
}
