import { organizationInSentence } from "@/app/(platform)/library/components/ShareAgentDialog/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { GrantCapability, sharerFirstName } from "@/services/org-team/grants";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { useDropRunLink } from "../../hooks/useDropRunLink";
import { useGraphShare } from "../../hooks/useGraphShare";
import { BuilderActions } from "../BuilderActions/BuilderActions";
import { BuilderPlanNotice } from "../BuilderActions/components/BuilderPlanNotice/BuilderPlanNotice";
import { BannerShell } from "../ReadOnlyBanner/components/BannerShell";
import {
  READ_ONLY_TITLE,
  ReadOnlyBanner,
} from "../ReadOnlyBanner/ReadOnlyBanner";

interface Props {
  startsFromTrigger: boolean;
}

/**
 * What someone who can't change the workflow can do with it: run it when it's
 * shared with their team to run, or duplicate it when it isn't a share. The
 * route behind Duplicate answers a share with "not found".
 */
export function ReadOnlyControls({ startsFromTrigger }: Props) {
  const graphShare = useGraphShare();
  const { share, coversVersion, isCheckingShare, hasShareError } = graphShare;
  const { organizationId } = useBuilderTenantScope();
  const { stoppedPlan } = useOrgWork(organizationId);
  const isKnown = !isCheckingShare && !hasShareError;
  const canRun =
    isKnown &&
    share?.capability === GrantCapability.Execute &&
    coversVersion &&
    !startsFromTrigger;
  useDropRunLink(isKnown && !canRun);

  return (
    <>
      <ReadOnlyReason {...graphShare} startsFromTrigger={startsFromTrigger} />
      {canRun ? (
        <BuilderActions isShared />
      ) : stoppedPlan ? (
        // The toolbar's own line, where there is no toolbar.
        <div className="absolute bottom-20 left-1/2 z-canvas-toolbar w-max -translate-x-1/2 sm:bottom-4">
          <BuilderPlanNotice organizationID={organizationId} status={null} />
        </div>
      ) : null}
    </>
  );
}

function ReadOnlyReason({
  share,
  coversVersion,
  isCheckingShare,
  hasShareError,
  retryShare,
  startsFromTrigger,
}: Props & ReturnType<typeof useGraphShare>) {
  const { organizationId } = useBuilderTenantScope();
  const organizationName = useOrgTeamStore(
    (state) => state.orgs.find((org) => org.id === organizationId)?.name ?? "",
  );

  if (isCheckingShare) return <BannerShell title={READ_ONLY_TITLE} />;
  if (hasShareError) {
    return (
      <BannerShell
        title={READ_ONLY_TITLE}
        hint="We couldn't check whether you can run it."
      >
        <Button variant="primary" size="small" onClick={retryShare}>
          Try again
        </Button>
      </BannerShell>
    );
  }
  if (!share) return <ReadOnlyBanner />;
  if (!coversVersion) {
    return (
      <BannerShell
        title={READ_ONLY_TITLE}
        hint="Another version of it is the one shared with your team."
      />
    );
  }
  if (share.capability !== GrantCapability.Execute) {
    const sharer = sharerFirstName(share);
    return (
      <BannerShell
        title="This workflow is shared with your team to view."
        hint={
          sharer
            ? `To run it, ask ${sharer} for run access.`
            : "To run it, ask whoever shared it for run access."
        }
      />
    );
  }
  if (startsFromTrigger) {
    return (
      <BannerShell
        title="This workflow is shared with your team."
        hint="It starts from a trigger, so you can't run it from here."
      />
    );
  }
  return (
    <BannerShell
      title="This workflow is shared with your team to run."
      hint={`It runs with your own connections, or ones your team or ${organizationInSentence(organizationName)} lets you use.`}
    />
  );
}
