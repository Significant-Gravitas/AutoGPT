import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Download04Icon } from "@hugeicons/core-free-icons";
import type { LocalExecutorDeployment, WindowsAppOffer } from "../../helpers";
import { ConnectedElsewhere } from "../ConnectedElsewhere/ConnectedElsewhere";
import { ControlName } from "../ControlName/ControlName";
import { WindowsSettings } from "../WindowsSettings/WindowsSettings";

interface Props {
  deployment: LocalExecutorDeployment;
  offer: WindowsAppOffer;
}

export function WindowsApp({ deployment, offer }: Props) {
  // Nothing to press until the deployment has said whether the newest
  // release has the app. The sentence for a release without it is laid out
  // unseen under the placeholder, so nothing moves when that is the answer.
  if (offer.kind === "checking") {
    return (
      <div className="relative" aria-hidden="true">
        <div className="invisible">
          <NoAppYet />
        </div>
        <Skeleton className="absolute inset-0" />
      </div>
    );
  }

  // Put on the page with the first answer already in it, which is not read
  // out. The look a minute later puts the download where the sentence was,
  // with no click: a screen reader is told. The folded line is outside it:
  // what a person opens themselves is not read out to them unasked.
  return (
    <>
      <div aria-live="polite">
        {offer.kind === "none" ? (
          <NoAppYet />
        ) : (
          <>
            {!deployment.isWhereTheAppConnects && (
              <WindowsSettings command={deployment.windowsSettingsCommand} />
            )}
            <Button
              as="NextLink"
              href={offer.url}
              target="_blank"
              rel="noopener noreferrer"
              variant="primary"
              size="small"
              leadingIcon={Download04Icon}
            >
              Download for Windows
            </Button>
            <Text variant="body-sm" tone="body" className="mt-3">
              Open the file. AutoGPT installs, starts, and asks you to sign in.
              After that it starts with Windows and stays connected.
            </Text>
            <Text variant="small" tone="secondary" className="mt-2">
              The app is not signed yet, so Windows asks before it opens the
              file: choose <ControlName>More info</ControlName>, then{" "}
              <ControlName>Run anyway</ControlName>.
            </Text>
          </>
        )}
      </div>
      {offer.kind === "download" && deployment.isWhereTheAppConnects && (
        <ConnectedElsewhere command={deployment.windowsSettingsCommand} />
      )}
    </>
  );
}

function NoAppYet() {
  return (
    <Text variant="body-sm" tone="body">
      The newest AutoGPT release has no Windows app to download yet. This card
      looks again by itself and shows the download when a release has it. Until
      then, see <ControlName>Other ways to install</ControlName> below.
    </Text>
  );
}
