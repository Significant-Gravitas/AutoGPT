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
import { toast } from "@/components/molecules/Toast/use-toast";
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
      .catch(() => {
        report("Could not save the project", 0, "");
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
      .catch(() => {
        report("Could not save the project", 0, "");
        return null;
      })
      .finally(() => setBusy(false));
  }

  function deleteProject(projectID: string) {
    setBusy(true);
    return deleteExperimentalDeleteLocalProject(projectID)
      .then((response) => {
        if (response.status !== 204) {
          report("Could not delete the project", response.status, "");
          return false;
        }
        void refresh();
        return true;
      })
      .catch(() => {
        report("Could not delete the project", 0, "");
        return false;
      })
      .finally(() => setBusy(false));
  }

  return {
    projects,
    isLoading: query.isLoading,
    isError: query.isError,
    isBusy,
    createProject,
    updateProject,
    deleteProject,
  };
}
