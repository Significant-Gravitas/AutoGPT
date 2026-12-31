import { useLayoutEffect, useState } from "react";
import { useHomePage } from "@/app/(platform)/home/useHomePage";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { getInputPlaceholder } from "./helpers";

interface Args {
  enabled: boolean;
  /** The onboarding greeting on screen: "A" answers the user's brain dump. */
  greetingPath?: string | null;
}

const AFTER_DUMP_PLACEHOLDER = "What should Otto take on first?";

export function useHomeComposer({ enabled, greetingPath = null }: Args) {
  const { dashboard } = useHomePage({ enabled });
  const { homeHint } = useExpertsLabels();
  const hasExistingWork = Boolean(
    enabled &&
      dashboard &&
      (dashboard.team.total > 0 ||
        dashboard.attention.length > 0 ||
        dashboard.active_tasks.length > 0 ||
        dashboard.upcoming_tasks.length > 0 ||
        dashboard.week.run_count > 0 ||
        (dashboard.recent_work?.total_count ?? 0) > 0 ||
        (dashboard.recent_work?.groups?.length ?? 0) > 0),
  );
  const [discoveryPlaceholder, setDiscoveryPlaceholder] = useState(
    getInputPlaceholder(),
  );

  useLayoutEffect(() => {
    function handleResize() {
      setDiscoveryPlaceholder(getInputPlaceholder(window.innerWidth));
    }
    handleResize();
    const queries = [
      window.matchMedia("(max-width: 500px)"),
      window.matchMedia("(max-width: 1080px)"),
    ];
    queries.forEach((query) => query.addEventListener("change", handleResize));
    return () => {
      queries.forEach((query) =>
        query.removeEventListener("change", handleResize),
      );
    };
  }, []);

  if (greetingPath === "A") {
    return { inputPlaceholder: AFTER_DUMP_PLACEHOLDER };
  }
  return {
    inputPlaceholder: hasExistingWork ? homeHint : discoveryPlaceholder,
  };
}
