import { Text } from "@/components/atoms/Text/Text";
import type { ComputerSystem, LocalExecutorDeployment } from "../../helpers";
import { InstallCommand } from "../InstallCommand/InstallCommand";
import { WindowsApp } from "../WindowsApp/WindowsApp";

interface Props {
  system: ComputerSystem;
  deployment: LocalExecutorDeployment | null;
  windowsAppDownload: string | null;
}

export function ComputerSetup({
  system,
  deployment,
  windowsAppDownload,
}: Props) {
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
        This AutoGPT deployment is reached over plain HTTP, which the Local PC
        executor refuses unless AutoGPT runs on that same computer. Serve it
        over HTTPS to connect a computer.
      </Text>
    );
  }

  if (system === "windows") {
    return <WindowsApp deployment={deployment} download={windowsAppDownload} />;
  }

  return <InstallCommand command={deployment.installCommands.unix} />;
}
