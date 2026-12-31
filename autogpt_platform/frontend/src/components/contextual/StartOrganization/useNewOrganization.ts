import { zodResolver } from "@hookform/resolvers/zod";
import { useEffect, useState } from "react";
import { type FieldErrors, useForm, useWatch } from "react-hook-form";

import { usePostV2CreateOrganization } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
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
} from "./helpers";

interface Args {
  /** The name AutoGPT set, which can't be changed here. */
  lockedName: string | null;
  /** What AutoGPT wrote about the company. */
  about: string | null;
  /** It is created only together with the team plan that waits. */
  isForPlan: boolean;
  /** Why the last try was refused, when the page around the form keeps it. */
  errors?: FieldErrors<NewOrganizationValues>;
  /** No plan can start with it, so nothing was created. Answers whether it was
   * explained; otherwise the reason stands under the name. */
  onPlanRefused: (name: string, error: unknown) => Promise<boolean>;
  /** Says why it couldn't be created, when the page around the form does. */
  onFailed?: (error: unknown) => void;
  onBusyChange?: (isBusy: boolean) => void;
  /** It is there, and opens next. */
  onCreated?: () => void;
}

/** Names an organization, creates it and opens it. */
export function useNewOrganization({
  lockedName,
  about: latestAbout,
  isForPlan,
  errors,
  onPlanRefused,
  onFailed,
  onBusyChange,
  onCreated,
}: Args) {
  const { openOrganization } = useOrganizationNavigation();
  const create = usePostV2CreateOrganization();
  const [isCreating, setIsCreatingState] = useState(false);
  // A text AutoGPT writes later never takes the place of what is being typed.
  const [about] = useState(latestAbout);
  const form = useForm<NewOrganizationValues>({
    resolver: zodResolver(newOrganizationSchema),
    errors,
    defaultValues: { name: lockedName ?? "", about: about ?? "" },
    reValidateMode: "onChange",
  });
  const name = useWatch({ control: form.control, name: "name" }).trim();

  // The form keeps an error the page takes back: its plan is another one now.
  useEffect(() => {
    const { error } = form.getFieldState("name");
    if (!errors && error?.type === "server") form.clearErrors("name");
  }, [errors, form]);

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
            // Null leaves it to the server, which may hold a text AutoGPT
            // wrote that this form didn't show. One that was shown and then
            // emptied stays empty.
            description: values.about || (about ? "" : null),
            for_team_plan: isForPlan,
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

  async function handleCreate(values: NewOrganizationValues) {
    setIsCreating(true);
    try {
      const org = await send(values);
      const { orgs, setOrgs } = useOrgTeamStore.getState();
      setOrgs([...orgs, normalizeOrg(org)]);
      onCreated?.();
      await openOrganization(org.id);
    } catch (error) {
      const isExplained =
        isForPlan &&
        isPlanRefusal(error) &&
        (await onPlanRefused(values.name, error));
      if (isExplained) return;
      if (onFailed) onFailed(error);
      else form.setError("name", { message: creationError(error) });
    } finally {
      setIsCreating(false);
    }
  }

  return {
    form,
    name,
    lockedName,
    isPrefilled: Boolean(about),
    isCreating,
    handleSubmit: form.handleSubmit(handleCreate),
  };
}
