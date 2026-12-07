"use client";

import { useReadCopilotSkill } from "@/app/api/__generated__/endpoints/skills/skills";
import { okData } from "@/app/api/helpers";

/** The skill's SKILL.md. An expert reads its own copy first; a skill it
 *  only lists by name falls back to the library's copy. */
export function useSkillDetail(name: string, expertId: string | null) {
  const own = useReadCopilotSkill(
    name,
    { expert_id: expertId },
    {
      query: {
        enabled: !!expertId,
        staleTime: 60_000,
        retry: false,
        select: okData,
      },
    },
  );
  const needsLibrary = !expertId || (own.isFetched && !own.data);
  const library = useReadCopilotSkill(name, undefined, {
    query: { enabled: needsLibrary, staleTime: 60_000, select: okData },
  });

  const skill = own.data ?? library.data ?? null;
  const isLoading = (!!expertId && own.isLoading) || library.isLoading;

  return {
    skill,
    isLoading,
    isError: !isLoading && !skill && (library.isFetched || library.isError),
  };
}
