import { zodResolver } from "@hookform/resolvers/zod";
import { type FormEvent, useState } from "react";
import { useForm, useWatch } from "react-hook-form";

import { usePostV2CreateOrganization } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { ApiError } from "@/lib/autogpt-server-api/helpers";
import { normalizeOrg } from "@/services/org-team/normalize";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationNavigation } from "@/services/org-team/useOrganizationNavigation";

import {
  creationError,
  isPlanRefusal,
  isSlugTaken,
  newOrganizationSchema,
  type NewOrganizationValues,
  slugsFor,
  type WaitingPlan,
  whatToCheck,
} from "./helpers";

interface Args {
  /** The team plan it is created with, and only on the terms shown here; null
   * where an organization needs none. */
  plan: WaitingPlan | null;
  /** The plan couldn't start with it, so nothing was created: what became of
   * the plan, undefined when that can't be read. Null when it was withdrawn,
   * which is said in place of the form. */
  readPlanAgain: (name: string) => Promise<WaitingPlan | null | undefined>;
  /** What was typed before, for a form that comes back. */
  typed?: NewOrganizationValues | null;
  onTyped?: (values: NewOrganizationValues) => void;
  onBusyChange?: (isBusy: boolean) => void;
  /** It is there, and opens next. */
  onCreated?: () => void;
}

const REFUSED = "refused";

/** Names an organization, creates it and opens it. */
export function useNewOrganization({
  plan,
  readPlanAgain,
  typed,
  onTyped,
  onBusyChange,
  onCreated,
}: Args) {
  const { openOrganization } = useOrganizationNavigation();
  const create = usePostV2CreateOrganization();
  const [isCreating, setIsCreatingState] = useState(false);
  // A text AutoGPT writes later never takes the place of what is being typed.
  const [about] = useState(plan?.about ?? null);
  const lockedName = plan?.name ?? null;
  /** The plan as it was shown when it turned out to be another one. */
  const [planBefore, setPlanBefore] = useState<WaitingPlan | null>(null);
  const [notice, setNotice] = useState<"changed" | "check" | null>(null);
  const form = useForm<NewOrganizationValues>({
    resolver: zodResolver(newOrganizationSchema),
    defaultValues: typed ?? {
      name: lockedName ?? "",
      about: about ?? "",
    },
    reValidateMode: "onChange",
  });
  const typedName = useWatch({ control: form.control, name: "name" }).trim();

  function setIsCreating(isBusy: boolean) {
    setIsCreatingState(isBusy);
    onBusyChange?.(isBusy);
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

  /** Answers whether the plan explains it: it is gone, or what it says now is
   * to be checked first. */
  async function explainByPlan(name: string, error?: ApiError) {
    const latest = await readPlanAgain(name);
    if (latest === null) return true;
    if (!plan || error?.status === 403) return false;
    const reason = whatToCheck(plan, latest, error);
    setNotice(reason);
    if (reason === "changed") setPlanBefore(plan);
    return reason !== null;
  }

  async function handleCreate(values: NewOrganizationValues) {
    setPlanBefore(null);
    setNotice(null);
    setIsCreating(true);
    try {
      // Nobody starts a plan on terms that weren't on the screen.
      if (plan && !plan.terms) {
        await explainByPlan(values.name);
        return;
      }
      const org = await send(values);
      const { orgs, setOrgs } = useOrgTeamStore.getState();
      setOrgs([...orgs, normalizeOrg(org)]);
      onCreated?.();
      await openOrganization(org.id);
    } catch (error) {
      if (plan && isPlanRefusal(error)) {
        if (await explainByPlan(values.name, error)) return;
      }
      form.setError("name", { type: REFUSED, message: creationError(error) });
    } finally {
      setIsCreating(false);
    }
  }

  function handleSubmit(event: FormEvent) {
    // A plan can get its name after something else was typed here.
    if (lockedName) form.setValue("name", lockedName);
    return form.handleSubmit(handleCreate)(event);
  }

  /** What was refused isn't what stands there any more. */
  function handleChange() {
    onTyped?.(form.getValues());
    if (form.getFieldState("name").error?.type === REFUSED) {
      form.clearErrors("name");
    }
  }

  return {
    form,
    name: lockedName ?? typedName,
    lockedName,
    planBefore,
    /** Why nothing was created, where the plan is what matters. */
    notice: notice && (plan?.terms ? notice : ("no-terms" as const)),
    isPrefilled: Boolean(about),
    isCreating,
    handleChange,
    handleSubmit,
  };
}
