import { zodResolver } from "@hookform/resolvers/zod";
import { type FormEvent, useState } from "react";
import { useForm, useWatch } from "react-hook-form";

import { usePostV2CreateOrganization } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import type { ApiError } from "@/lib/autogpt-server-api/helpers";
import { normalizeOrg } from "@/services/org-team/normalize";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationNavigation } from "@/services/org-team/useOrganizationNavigation";

import type { PlanNotice } from "./components/PlanNote";
import {
  ALREADY_CREATED,
  type CreatingState,
  creationError,
  hasToCheck,
  isOtherPlan,
  isPlanRefusal,
  isSlugTaken,
  newOrganizationSchema,
  type NewOrganizationValues,
  type OrganizationDraft,
  slugsFor,
  type WaitingPlan,
} from "./helpers";
import { useOrganizationCreatedAfterAll } from "./useOrganizationCreatedAfterAll";
import type { PlanAnswer } from "./useReadPlanAgain";

interface Args {
  /** The team plan it is created with, and only on the terms shown here; null
   * where an organization needs none. */
  plan: WaitingPlan | null;
  /** The plan couldn't start with it: what became of that, undefined when it
   * can't be read. */
  readPlanAgain: () => Promise<PlanAnswer | undefined>;
  /** Nothing was created, and the plan is gone: that is said in place of the
   * form. */
  onWithdrawn: (name: string) => void;
  /** What was typed before, for a form that comes back. */
  draft?: OrganizationDraft | null;
  onDraft?: (draft: OrganizationDraft) => void;
  onCreating?: (state: CreatingState) => void;
  /** It is there, and opens next. */
  onCreated?: () => void;
}

const REFUSED = "refused";

/** Names an organization, creates it and opens it. */
export function useNewOrganization({
  plan,
  readPlanAgain,
  onWithdrawn,
  draft,
  onDraft,
  onCreating,
  onCreated,
}: Args) {
  const { openOrganization } = useOrganizationNavigation();
  const { noteOrganizations, findCreated } = useOrganizationCreatedAfterAll();
  const create = usePostV2CreateOrganization();
  const [creating, setCreatingState] = useState<CreatingState>(null);
  // A text AutoGPT writes later never takes the place of what is being typed.
  const [about] = useState(plan?.about ?? null);
  const lockedName = plan?.name ?? null;
  // The plan they know: the first one on the screen, then the one they last
  // pressed on. However another one arrives, it is shown beside that.
  const [knownPlan, setKnownPlan] = useState(draft?.plan ?? plan);
  if (!knownPlan?.terms && plan?.terms) setKnownPlan(plan);
  const planBefore = isOtherPlan(plan, knownPlan) ? knownPlan : null;
  /** The last press created nothing because of the plan. */
  const [isHeldBack, setIsHeldBack] = useState(false);
  const form = useForm<NewOrganizationValues>({
    resolver: zodResolver(newOrganizationSchema),
    defaultValues: draft?.values ?? {
      name: lockedName ?? "",
      about: about ?? "",
    },
    reValidateMode: "onChange",
  });
  const typedName = useWatch({ control: form.control, name: "name" }).trim();

  function setCreating(state: CreatingState) {
    setCreatingState(state);
    onCreating?.(state);
  }

  // The address comes from the name; a taken one makes way for the next.
  async function send(values: NewOrganizationValues) {
    let taken: unknown;
    for (const slug of slugsFor(values.name)) {
      try {
        const response = await create.mutateAsync({
          data: {
            name: values.name,
            slug,
            // Null leaves it to the server, which may hold a newer text
            // AutoGPT wrote than the one this form started from.
            description:
              values.about === (about ?? "").trim() ? null : values.about,
            for_team_plan: plan !== null,
            team_plan_version: plan?.terms?.version,
          },
        });
        return response.data as OrgResponse;
      } catch (error) {
        if (!isSlugTaken(error)) throw error;
        taken = error;
      }
    }
    throw taken;
  }

  /** Answers how it goes on when the plan explains it: it has started already,
   * it is gone, or what it says now is to be checked first. */
  async function explainByPlan(
    shown: WaitingPlan,
    name: string,
    error?: ApiError,
  ): Promise<{ then: CreatingState } | null> {
    const latest = await readPlanAgain();
    if (latest && !latest.plan) {
      const createdID = await findCreated(name, latest);
      if (createdID === undefined) return { then: "unchecked" };
      if (createdID === null) {
        onWithdrawn(name);
        return { then: null };
      }
      toast({ title: ALREADY_CREATED });
      onCreated?.();
      await openOrganization(createdID);
      return { then: null };
    }
    if (error?.status === 403) return null;
    const isToCheck = hasToCheck(shown, latest?.plan ?? undefined, error);
    setIsHeldBack(isToCheck);
    return isToCheck ? { then: null } : null;
  }

  async function handleCreate(values: NewOrganizationValues) {
    setKnownPlan(plan);
    setIsHeldBack(false);
    onDraft?.({ values, plan });
    setCreating("sending");
    let next: CreatingState = null;
    try {
      if (plan) await noteOrganizations();
      // Nobody starts a plan on terms that weren't on the screen.
      if (plan && !plan.terms) {
        next = (await explainByPlan(plan, values.name))?.then ?? null;
        return;
      }
      const org = await send(values);
      const { orgs, setOrgs } = useOrgTeamStore.getState();
      setOrgs([...orgs, normalizeOrg(org)]);
      onCreated?.();
      await openOrganization(org.id);
    } catch (error) {
      if (plan && isPlanRefusal(error)) {
        const explained = await explainByPlan(plan, values.name, error);
        next = explained?.then ?? null;
        if (explained) return;
      }
      form.setError("name", { type: REFUSED, message: creationError(error) });
    } finally {
      setCreating(next);
    }
  }

  function handleSubmit(event: FormEvent) {
    // A plan can get its name after something else was typed here.
    if (lockedName) form.setValue("name", lockedName);
    return form.handleSubmit(handleCreate)(event);
  }

  /** What was refused isn't what stands there any more. */
  function handleChange() {
    onDraft?.({ values: form.getValues(), plan: knownPlan });
    if (form.getFieldState("name").error?.type === REFUSED) {
      form.clearErrors("name");
    }
  }

  /** What to know about the plan before they press. */
  function currentNotice(): PlanNotice | null {
    if (creating === "unchecked") return "unchecked";
    if (isHeldBack && !plan?.terms) return "no-terms";
    if (planBefore) return isHeldBack ? "changed" : "changed-meanwhile";
    return isHeldBack ? "check" : null;
  }

  return {
    form,
    name: lockedName ?? typedName,
    lockedName,
    planBefore,
    notice: currentNotice(),
    isPrefilled: Boolean(about),
    isCreating: creating === "sending",
    handleChange,
    handleSubmit,
  };
}
