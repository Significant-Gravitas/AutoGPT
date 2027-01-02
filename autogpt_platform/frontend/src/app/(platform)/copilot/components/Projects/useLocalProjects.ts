"use client";

import {
  deleteExperimentalDeleteLocalProject,
  getGetExperimentalListLocalProjectsQueryKey,
  postExperimentalCreateLocalProject,
  putExperimentalUpdateLocalProject,
  useGetExperimentalListLocalProjects,
} from "@/app/api/__generated__/endpoints/copilot/copilot";
import type { LocalProject } from "@/app/api/__generated__/models/localProject";
import type { LocalProjectInput } from "@/app/api/__generated__/models/localProjectInput";
import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

const NO_PROJECTS: LocalProject[] = [];

function failureText(status: number, fallback: string) {
  if (status === 409 || status === 422) return fallback;
  if (status === 404) return "That project no longer exists.";
  return "Try again in a moment.";
}

// A person's saved projects, and saving, changing and deleting them. Every
// call is for the signed-in account only; the server never returns another
// account's projects.
export function useLocalProjects(enabled = true) {
  const queryClient = useQueryClient();
  const [isBusy, setBusy] = useState(false);
  const query = useGetExperimentalListLocalProjects({
    query: { enabled, staleTime: 5_000 },
  });
  const projects = query.data?.status === 200 ? query.data.data : NO_PROJECTS;

  function refresh() {
    return queryClient.invalidateQueries({
      queryKey: getGetExperimentalListLocalProjectsQueryKey(),
    });
  }

  function report(title: string, status: number, fallback: string) {
    toast({
      variant: "destructive",
      title,
      description: failureText(status, fallback),
    });
  }

  // The configured mutator throws an ApiError for a non-success response, so a
  // refusal (project limit, invalid entry, project gone) arrives here with its
  // status and the server's reason. Only a transport failure gets the generic
  // advice.
  function reportError(title: string, error: unknown, fallback: string) {
    if (error instanceof ApiError && error.status >= 400) {
      const reason =
        (error.status === 409 || error.status === 422) && error.message
          ? error.message
          : failureText(error.status, fallback);
      toast({ variant: "destructive", title, description: reason });
      return;
    }
    report(title, 0, fallback);
  }

  // Each resolves to the saved project, or null after telling the person why
  // it was not saved.
  function createProject(input: LocalProjectInput) {
    setBusy(true);
    return postExperimentalCreateLocalProject(input)
      .then((response) => {
        if (response.status !== 201) {
          report(
            "Could not save the project",
            response.status,
            "You may have reached the limit of saved projects, or one of the entries is not valid.",
          );
          return null;
        }
        void refresh();
        return response.data;
      })
      .catch((error: unknown) => {
        // Saving is behind the plan check; "try again" can't succeed there.
        if (
          toastIfPlanRequired(error, "Saving a project needs an active plan")
        ) {
          return null;
        }
        reportError(
          "Could not save the project",
          error,
          "You may have reached the limit of saved projects, or one of the entries is not valid.",
        );
        return null;
      })
      .finally(() => setBusy(false));
  }

  function updateProject(projectID: string, input: LocalProjectInput) {
    setBusy(true);
    return putExperimentalUpdateLocalProject(projectID, input)
      .then((response) => {
        if (response.status !== 200) {
          report(
            "Could not save the project",
            response.status,
            "One of the entries is not valid.",
          );
          return null;
        }
        void refresh();
        return response.data;
      })
      .catch((error: unknown) => {
        // Saving is behind the plan check; "try again" can't succeed there.
        if (
          toastIfPlanRequired(error, "Saving a project needs an active plan")
        ) {
          return null;
        }
        reportError(
          "Could not save the project",
          error,
          "One of the entries is not valid.",
        );
        return null;
      })
      .finally(() => setBusy(false));
  }

  function deleteProject(projectID: string) {
    setBusy(true);
    return deleteExperimentalDeleteLocalProject(projectID)
      .then((response) => {
        if (response.status !== 204) {
          report(
            "Could not delete the project",
            response.status,
            "Try again in a moment.",
          );
          return false;
        }
        void refresh();
        return true;
      })
      .catch((error: unknown) => {
        reportError(
          "Could not delete the project",
          error,
          "Try again in a moment.",
        );
        return false;
      })
      .finally(() => setBusy(false));
  }

  return {
    projects,
    isLoading: query.isLoading,
    isError: query.isError,
    retry: query.refetch,
    isBusy,
    createProject,
    updateProject,
    deleteProject,
  };
}
