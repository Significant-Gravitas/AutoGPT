import { keepPreviousData, useQueries, useQuery } from "@tanstack/react-query";
import { useRef, useState } from "react";

import type { Expert } from "@/lib/api/experts";
import { listRoutines, routineKeys } from "@/lib/api/routines";
import { searchBucket, searchKeys } from "@/lib/api/search";
import type { WorkspaceFile } from "@/lib/api/workspace";
import { useMountEffect } from "@/lib/useMountEffect";

import {
  includesScope,
  searchChats,
  searchExperts,
  searchRoutines,
  searchSections,
  toWorkspaceFile,
  type ChatGroup,
  type SearchScope,
} from "./helpers";

// A non-empty file search is paid for and rate limited on the server, so it
// waits until the typing settles.
const FILE_SEARCH_DELAY_MS = 300;
const RESULTS_STALE_MS = 30_000;

interface Args {
  groups: ChatGroup[];
  experts: Expert[];
  /** The team itself is still loading, or failed with nothing to show. */
  isExpertsLoading: boolean;
  isExpertsError: boolean;
}

/** The drawer's search: the typed text, its scope and what each scope found. */
export function useDrawerSearch({ groups, experts, isExpertsLoading, isExpertsError }: Args) {
  const [query, setQueryText] = useState("");
  const [settledQuery, setSettledQuery] = useState("");
  const [scope, setScope] = useState<SearchScope>("all");
  const [openFile, setOpenFile] = useState<WorkspaceFile | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const needle = query.trim();

  useMountEffect(() => () => clearTimeout(timer.current));

  const wantsFiles = includesScope(scope, "files") && settledQuery !== "";
  const files = useQuery({
    queryKey: searchKeys.global("files", settledQuery),
    queryFn: ({ signal }) => searchBucket("files", settledQuery, { signal }),
    enabled: wantsFiles,
    staleTime: RESULTS_STALE_MS,
    // The last answer stays up while the next one loads, so the list doesn't blink.
    placeholderData: keepPreviousData,
    select: (data) => data.files.map(toWorkspaceFile),
  });

  const wantsRoutines = includesScope(scope, "routines") && needle !== "";
  const routines = useQueries({
    queries: experts.map((expert) => ({
      queryKey: routineKeys.list(expert.id),
      queryFn: () => listRoutines(expert.id),
      enabled: wantsRoutines,
      staleTime: RESULTS_STALE_MS,
    })),
  });

  function setQuery(text: string) {
    setQueryText(text);
    clearTimeout(timer.current);
    const next = text.trim();
    if (!next) {
      setSettledQuery("");
      return;
    }
    timer.current = setTimeout(() => setSettledQuery(next), FILE_SEARCH_DELAY_MS);
  }

  function reset() {
    clearTimeout(timer.current);
    setQueryText("");
    setSettledQuery("");
    setScope("all");
  }

  function refetch() {
    return Promise.all([
      wantsFiles ? files.refetch() : null,
      ...(wantsRoutines ? routines.map((routine) => routine.refetch()) : []),
    ]);
  }

  const routinesByExpert = experts.map((expert, index) => ({
    expert,
    routines: routines[index]?.data ?? [],
  }));
  const sections = searchSections(scope, {
    chats: includesScope(scope, "chats") ? searchChats(groups, needle) : [],
    experts: includesScope(scope, "experts") ? searchExperts(experts, needle) : [],
    files: wantsFiles ? (files.data ?? []) : [],
    routines: wantsRoutines ? searchRoutines(routinesByExpert, needle) : [],
  });
  const isFilesPending =
    includesScope(scope, "files") &&
    needle !== "" &&
    (needle !== settledQuery || (files.isFetching && !files.data));
  const isRoutinesPending = wantsRoutines && routines.some((routine) => routine.isPending);
  // Experts and routines are both read from the team, so neither can say
  // "no match" before it has loaded.
  const readsTeam =
    needle !== "" && (includesScope(scope, "experts") || includesScope(scope, "routines"));
  const failures = [
    readsTeam && isExpertsError ? "Couldn't load your team." : null,
    wantsFiles && files.isError ? "Couldn't search your files." : null,
    wantsRoutines && routines.some((routine) => routine.isError)
      ? "Couldn't load every routine."
      : null,
  ].filter((failure) => failure !== null);

  return {
    query,
    setQuery,
    scope,
    setScope,
    sections,
    isPending: isFilesPending || isRoutinesPending || (readsTeam && isExpertsLoading),
    failures,
    refetch,
    reset,
    openFile,
    setOpenFile,
  };
}
