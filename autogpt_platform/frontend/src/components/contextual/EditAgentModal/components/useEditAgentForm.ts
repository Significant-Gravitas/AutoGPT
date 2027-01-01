import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import * as Sentry from "@sentry/nextjs";
import {
  getGetV2ListMySubmissionsQueryKey,
  usePutV2EditStoreSubmission,
} from "@/app/api/__generated__/endpoints/store/store";
import { StoreSubmission } from "@/app/api/__generated__/models/storeSubmission";
import { StoreSubmissionEditRequest } from "@/app/api/__generated__/models/storeSubmissionEditRequest";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useStoreCategories } from "@/hooks/useStoreCategories";
import { validateYouTubeUrl } from "@/lib/utils";
import { SUB_HEADING_MAX } from "../../PublishAgentModal/components/AgentInfoStep/helpers";
import { zodResolver } from "@hookform/resolvers/zod";
import { useQueryClient } from "@tanstack/react-query";
import React from "react";
import { useForm } from "react-hook-form";
import z from "zod";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

interface useEditAgentFormProps {
  submission: StoreSubmissionEditRequest & {
    store_listing_version_id: string | undefined;
    graph_id: string;
    organization_id: string | null;
    team_id: string | null;
  };
  onSuccess: (submission: StoreSubmission) => void;
  onClose: () => void;
}

export const useEditAgentForm = ({
  submission,
  onSuccess,
  onClose,
}: useEditAgentFormProps) => {
  const editAgentSchema = z.object({
    title: z
      .string()
      .min(1, "Title is required")
      .max(100, "Title must be less than 100 characters"),
    subheader: z
      .string()
      .trim()
      .min(1, "Tagline is required")
      .max(
        SUB_HEADING_MAX,
        `Tagline must be ${SUB_HEADING_MAX} characters or less`,
      ),
    youtubeLink: z
      .string()
      .refine(validateYouTubeUrl, "Please enter a valid YouTube URL"),
    category: z.string().min(1, "Category is required"),
    description: z
      .string()
      .min(1, "Description is required")
      .max(1000, "Description must be less than 1000 characters"),
    changes_summary: z
      .string()
      .min(1, "Changes summary is required")
      .max(500, "Changes summary must be less than 500 characters"),
    agentOutputDemo: z
      .string()
      .refine(validateYouTubeUrl, "Please enter a valid YouTube URL"),
  });

  type EditAgentFormData = z.infer<typeof editAgentSchema>;

  const [images, setImages] = React.useState<string[]>(
    Array.from(new Set(submission.image_urls || [])), // Remove duplicates
  );
  const [isSubmitting, setIsSubmitting] = React.useState(false);

  const { mutateAsync: editSubmission } = usePutV2EditStoreSubmission({
    request: getTenantRequestInit(
      submission.organization_id,
      submission.team_id,
    ),
  });

  const queryClient = useQueryClient();
  const { toast } = useToast();

  const {
    categories,
    isUnavailable: categoriesUnavailable,
    placeholder: categoryPlaceholder,
  } = useStoreCategories();

  const form = useForm<EditAgentFormData>({
    resolver: zodResolver(editAgentSchema),
    defaultValues: {
      title: submission.name,
      subheader: submission.sub_heading,
      youtubeLink: submission.video_url || "",
      category: submission.categories?.[0] || "",
      description: submission.description,
      changes_summary: submission.changes_summary || "",
      agentOutputDemo: submission.agent_output_demo_url || "",
    },
  });

  const categoryOptions = categories.map((category) => ({
    value: category.value,
    label: category.label,
  }));

  const handleImagesChange = React.useCallback((newImages: string[]) => {
    setImages(newImages);
  }, []);

  async function handleFormSubmit(data: EditAgentFormData) {
    // Validate that at least one image is present
    if (images.length === 0) {
      form.setError("root", {
        type: "manual",
        message: "At least one image is required",
      });
      return;
    }

    const filteredCategories = [data.category].filter(Boolean);
    setIsSubmitting(true);

    try {
      const response = await editSubmission({
        storeListingVersionId: submission.store_listing_version_id!,
        data: {
          name: data.title,
          sub_heading: data.subheader,
          description: data.description,
          image_urls: images,
          video_url: data.youtubeLink || "",
          agent_output_demo_url: data.agentOutputDemo || "",
          categories: filteredCategories,
          changes_summary: data.changes_summary,
        },
      });

      // Extract the StoreSubmission from the response
      if (response.status === 200 && response.data) {
        toast({
          title: "Workflow Updated",
          description:
            "Your workflow submission has been updated successfully.",
          duration: 3000,
          variant: "default",
        });

        queryClient.invalidateQueries({
          queryKey: getGetV2ListMySubmissionsQueryKey(),
        });

        // Call onSuccess and explicitly close the modal
        onSuccess(response.data);
        onClose();
      } else {
        throw new Error("Failed to update submission");
      }
    } catch (error) {
      if (
        toastIfPlanRequired(
          error,
          "Publishing needs an active plan",
          submission.organization_id,
        )
      )
        return;
      Sentry.captureException(error);
      toast({
        title: "Edit Workflow Error",
        description:
          "An error occurred while editing the workflow. Please try again.",
        duration: 3000,
        variant: "destructive",
      });
    } finally {
      setIsSubmitting(false);
    }
  }

  return {
    form,
    images,
    isSubmitting,
    handleFormSubmit,
    handleImagesChange,
    categoryOptions,
    categoriesUnavailable,
    categoryPlaceholder,
  };
};
