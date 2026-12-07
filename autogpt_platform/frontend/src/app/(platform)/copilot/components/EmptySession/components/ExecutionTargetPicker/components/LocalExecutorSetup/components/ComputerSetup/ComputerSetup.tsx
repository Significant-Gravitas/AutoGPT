import { Text } from "@/components/atoms/Text/Text";
import type {
  ComputerSystem,
  LocalExecutorDeployment,
  WindowsAppOffer,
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
        This AutoGPT is reached over plain HTTP. A computer can only connect
        over HTTPS, unless AutoGPT runs on that same computer.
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
