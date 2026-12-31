import {
  GrantCapability,
  organizationInSentence,
} from "@/app/(platform)/library/components/ShareAgentDialog/helpers";
import { sharerFirstName } from "@/app/(platform)/library/components/SharedWithTeamsSection/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useBuilderTenantScope } from "../../hooks/useBuilderTenantScope";
import { useDropRunLink } from "../../hooks/useDropRunLink";
import { useIsReadOnlyGraph } from "../../hooks/useIsReadOnlyGraph";
import { useGraphShare } from "../../hooks/useGraphShare";
import { BuilderActions } from "../BuilderActions/BuilderActions";
import { BannerShell } from "../ReadOnlyBanner/components/BannerShell";
import {
  READ_ONLY_TITLE,
  ReadOnlyBanner,
  STARTS_FROM_TRIGGER,
} from "../ReadOnlyBanner/ReadOnlyBanner";

interface Props {
  startsFromTrigger: boolean;
}

/**
 * What someone who can't change the workflow can do with it: run it when it's
 * shared with their team to run or belongs to their whole company, or duplicate
 * it when it isn't a share. The route behind Duplicate answers a share with
 * "not found".
 */
export function ReadOnlyControls({ startsFromTrigger }: Props) {
  const { share, coversVersion, isCheckingShare, hasShareError, retryShare } =
    useGraphShare();
  const { keptBy } = useIsReadOnlyGraph();
  const isCompanyWide = keptBy !== null;
  const { organizationId } = useBuilderTenantScope();
  const organizationName = useOrgTeamStore(
    (state) => state.orgs.find((org) => org.id === organizationId)?.name ?? "",
  );
  const canRun =
    !startsFromTrigger &&
    (isCompanyWide ||
      (share?.capability === GrantCapability.Execute && coversVersion));
  const isKnown = isCompanyWide || (!isCheckingShare && !hasShareError);
  useDropRunLink(isKnown && !canRun);

  if (isCompanyWide) {
    return (
      <>
        <ReadOnlyBanner startsFromTrigger={startsFromTrigger} />
        {canRun ? <BuilderActions isShared canSchedule /> : null}
      </>
    );
  }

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
        hint={STARTS_FROM_TRIGGER}
      />
    );
  }
  return (
    <>
      <BannerShell
        title="This workflow is shared with your team to run."
        hint={`It runs with your own connections, or ones your team or ${organizationInSentence(organizationName)} lets you use.`}
      />
      <BuilderActions isShared />
    </>
  );
}
