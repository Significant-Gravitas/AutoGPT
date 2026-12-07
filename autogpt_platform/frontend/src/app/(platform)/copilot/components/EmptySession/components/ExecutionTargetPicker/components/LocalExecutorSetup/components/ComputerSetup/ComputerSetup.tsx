import { Text } from "@/components/atoms/Text/Text";
import {
  HTTPS_NEEDED,
  type ComputerSystem,
  type LocalExecutorDeployment,
  type WindowsAppOffer,
} from "../../helpers";
import { InstallCommand } from "../InstallCommand/InstallCommand";
import { MacSetup } from "../MacSetup/MacSetup";
import { WindowsApp } from "../WindowsApp/WindowsApp";

interface Props {
  system: ComputerSystem;
  deployment: LocalExecutorDeployment | null;
  windowsAppOffer: WindowsAppOffer;
}

export function ComputerSetup({ system, deployment, windowsAppOffer }: Props) {
  if (!deployment) {
    return (
      <Text variant="body-sm" tone="secondary">
        Loading deployment settings…
      </Text>
    );
  }

  // The Windows app refuses plain HTTP to another computer, as the command's
  // install does, so no tab offers either.
  if (deployment.installCommands === null) {
    return (
      <Text variant="body-sm" tone="body">
        {HTTPS_NEEDED}
      </Text>
    );
  }

  if (system === "windows") {
    return <WindowsApp deployment={deployment} offer={windowsAppOffer} />;
  }

  if (system === "macos") {
    return <MacSetup command={deployment.installCommands.unix} />;
  }

  return <InstallCommand command={deployment.installCommands.unix} />;
}
