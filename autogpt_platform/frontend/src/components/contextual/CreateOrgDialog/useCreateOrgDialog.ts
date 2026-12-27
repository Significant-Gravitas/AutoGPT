"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useForm, useWatch } from "react-hook-form";

import {
  getGetV2GetPersonalOrganizationContextQueryKey,
  usePostV2CreateOrganization,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useOrganizationNavigation } from "@/services/org-team/useOrganizationNavigation";
import { normalizeOrg } from "@/services/org-team/normalize";
import { useOrgTeamStore } from "@/services/org-team/store";

import {
  createOrgSchema,
  slugForRequiredName,
  slugify,
  type CreateOrgFormValues,
} from "./schema";

interface Args {
  onClose: () => void;
  forTeamPlan: boolean;
  requiredName: string;
  about: string;
}

export function useCreateOrgDialog({
  onClose,
  forTeamPlan,
  requiredName,
  about,
}: Args) {
  const queryClient = useQueryClient();
  // As the form opened with it: a text written since isn't in the form, so
  // leaving that empty says nothing about it.
  const [shownAbout] = useState(about);
  const { setOrgs } = useOrgTeamStore();
  const { openOrganization } = useOrganizationNavigation();

  const form = useForm<CreateOrgFormValues>({
    resolver: zodResolver(createOrgSchema),
    defaultValues: {
      name: requiredName,
      slug: slugForRequiredName(requiredName),
      description: shownAbout,
    },
    mode: "onChange",
  });

  const name = useWatch({ control: form.control, name: "name" });

  const { mutateAsync: createOrg, isPending } = usePostV2CreateOrganization({
    mutation: {
      onError: (error) => {
        toast({
          title: "Failed to create organization",
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
        if (!forTeamPlan) return;
        // The plan may not wait any more, or for another name.
        void queryClient.invalidateQueries({
          queryKey: getGetV2GetPersonalOrganizationContextQueryKey(),
        });
      },
    },
  });

  function handleNameChange(name: string) {
    form.setValue("name", name, { shouldValidate: true });
    if (!form.getFieldState("slug").isDirty) {
      form.setValue("slug", slugify(name), { shouldValidate: true });
    }
  }

  async function handleSubmit(values: CreateOrgFormValues) {
    let response;
    try {
      response = await createOrg({
        data: {
          name: values.name,
          slug: values.slug,
          // Null leaves it to the server, which may hold a text AutoGPT wrote
          // that this form didn't show. One it did show and that was emptied
          // stays empty.
          description: values.description || (shownAbout ? "" : null),
          for_team_plan: forTeamPlan,
        },
      });
    } catch {
      // onError already surfaced the failure toast; swallow the rejection so
      // it doesn't escape the submit handler unhandled.
      return;
    }
    const org = response.data as OrgResponse;
    setOrgs([...useOrgTeamStore.getState().orgs, normalizeOrg(org)]);
    handleClose();
    const created = {
      title: `Organization "${org.name}" created`,
      variant: "success",
      replaceKey: `organization-created-${org.id}`,
    } as const;
    toast(created);
    if (await openOrganization(org.id)) {
      toast({ ...created, description: "You're working in it now." });
    }
  }

  function handleClose() {
    form.reset();
    onClose();
  }

  return {
    form,
    name,
    isPrefilled: !!shownAbout,
    isPending,
    handleNameChange,
    handleSubmit,
    handleClose,
  };
}
