import { Text } from "@/components/atoms/Text/Text";
import type { ComputerSystem, LocalExecutorDeployment } from "../../helpers";
import { InstallCommand } from "../InstallCommand/InstallCommand";
import { MacSetup } from "../MacSetup/MacSetup";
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
    // The look a minute later puts the download where the sentence was, with
    // no click: a screen reader is told.
    return (
      <div aria-live="polite">
        <WindowsApp deployment={deployment} download={windowsAppDownload} />
      </div>
    );
  }

  if (system === "macos") {
    return <MacSetup command={deployment.installCommands.unix} />;
  }

  return <InstallCommand command={deployment.installCommands.unix} />;
}
