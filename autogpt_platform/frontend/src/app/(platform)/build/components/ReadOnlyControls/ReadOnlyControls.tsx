import { GrantCapability } from "@/app/(platform)/library/components/ShareAgentDialog/helpers";
import { useGraphShare } from "../../hooks/useGraphShare";
import { BuilderActions } from "../BuilderActions/BuilderActions";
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
 * shared with their team to run, or make a copy when it isn't a share. A
 * share never offers a copy, which the server refuses.
 */
export function ReadOnlyControls({ startsFromTrigger }: Props) {
  const { share, isCheckingShare } = useGraphShare();

  if (isCheckingShare) return <BannerShell title={READ_ONLY_TITLE} />;
  if (!share) return <ReadOnlyBanner />;
  if (share.capability !== GrantCapability.Execute) {
    return (
      <BannerShell
        title="This workflow is shared with your team to view."
        hint="To run it, ask whoever shared it for run access."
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
    <>
      <BannerShell
        title="This workflow is shared with your team to run."
        hint="It runs with your own connections, or ones your team lets you use."
      />
      <BuilderActions isShared />
    </>
  );
}
