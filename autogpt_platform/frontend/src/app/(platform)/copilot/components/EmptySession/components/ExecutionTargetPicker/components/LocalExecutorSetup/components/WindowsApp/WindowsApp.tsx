import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Download04Icon } from "@hugeicons/core-free-icons";
import type { LocalExecutorDeployment } from "../../helpers";
import { ControlName } from "../ControlName/ControlName";
import { WindowsSettings } from "../WindowsSettings/WindowsSettings";

interface Props {
  deployment: LocalExecutorDeployment;
  download: string | null;
}

export function WindowsApp({ deployment, download }: Props) {
  if (!download) {
    return (
      <Text variant="body-sm" tone="body">
        The newest AutoGPT release has no Windows app to download yet. This card
        looks again by itself and shows the download when a release has it.
        Until then, see <ControlName>Other ways to install</ControlName> below.
      </Text>
    );
  }

  return (
    <>
      {!deployment.isWhereTheAppConnects && (
        <WindowsSettings command={deployment.windowsSettingsCommand} />
      )}
      <Button
        as="NextLink"
        href={download}
        target="_blank"
        rel="noopener noreferrer"
        variant="primary"
        size="small"
        leadingIcon={Download04Icon}
      >
        Download for Windows
      </Button>
      <Text variant="body-sm" tone="body" className="mt-3">
        Open the file. AutoGPT installs, starts, and asks you to sign in. After
        that it starts with Windows and stays connected.
      </Text>
      <Text variant="small" tone="secondary" className="mt-2">
        The app is not signed yet, so Windows asks before it opens the file:
        choose <ControlName>More info</ControlName>, then{" "}
        <ControlName>Run anyway</ControlName>.
      </Text>
    </>
  );
}
