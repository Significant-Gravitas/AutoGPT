"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { useForm } from "react-hook-form";
import { z } from "zod";

import { usePatchV2UpdateOrganization } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { COMPANY_ABOUT_MAX_LENGTH } from "@/components/contextual/CompanyAboutField/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useOrgTeamStore } from "@/services/org-team/store";

const orgProfileSchema = z.object({
  name: z
    .string()
    .trim()
    .min(1, "Name is required")
    .max(100, "Name must be 100 characters or less"),
  slug: z
    .string()
    .trim()
    .min(3, "Slug must be at least 3 characters")
    .max(50, "Slug must be 50 characters or less")
    .regex(
      /^[a-z0-9]+(?:-[a-z0-9]+)*$/,
      "Lowercase letters, numbers and dashes only",
    ),
  description: z
    .string()
    .trim()
    .max(COMPANY_ABOUT_MAX_LENGTH, "Must be 2,000 characters or less")
    .optional(),
});

export type OrgProfileFormValues = z.infer<typeof orgProfileSchema>;

const FIELDS = ["name", "slug", "description"] as const;

interface Args {
  org: OrgResponse;
  onSaved: () => void;
}

export function useOrgProfileSection({ org, onSaved }: Args) {
  const { setOrgs } = useOrgTeamStore();

  const form = useForm<OrgProfileFormValues>({
    resolver: zodResolver(orgProfileSchema),
    defaultValues: {
      name: org.name,
      slug: org.slug,
      description: org.description ?? "",
    },
    mode: "onChange",
  });

  const { mutateAsync: updateOrg, isPending } = usePatchV2UpdateOrganization({
    mutation: {
      onError: (error) => {
        toast({
          title: "Failed to update organization",
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
      },
    },
  });

  async function handleSubmit(values: OrgProfileFormValues) {
    const about = values.description ?? "";
    const sent = form.getValues();
    let response;
    try {
      response = await updateOrg({
        orgId: org.id,
        data: {
          name: values.name !== org.name ? values.name : undefined,
          slug: values.slug !== org.slug ? values.slug : undefined,
          // Empty clears it. A personal space has no such text.
          description:
            !org.is_personal && about !== (org.description ?? "")
              ? about
              : undefined,
        },
      });
    } catch {
      // onError already surfaced the failure toast; swallow the rejection so
      // it doesn't escape the submit handler unhandled.
      return;
    }
    const updated = response.data as OrgResponse;
    // Keep the switcher's org list in step with the rename, reading the list
    // at write time so a concurrent update isn't clobbered by a render-time
    // snapshot.
    setOrgs(
      useOrgTeamStore
        .getState()
        .orgs.map((o) =>
          o.id === updated.id
            ? { ...o, name: updated.name, slug: updated.slug }
            : o,
        ),
    );
    const typed = form.getValues();
    form.reset({
      name: updated.name,
      slug: updated.slug,
      description: updated.description ?? "",
    });
    // What was typed while the save was on its way stays, still to be saved.
    for (const field of FIELDS) {
      if (typed[field] !== sent[field]) {
        form.setValue(field, typed[field], { shouldDirty: true });
      }
    }
    toast({ title: "Organization updated", variant: "success" });
    onSaved();
  }

  return {
    form,
    isPending,
    isDirty: form.formState.isDirty,
    handleSubmit,
  };
}
