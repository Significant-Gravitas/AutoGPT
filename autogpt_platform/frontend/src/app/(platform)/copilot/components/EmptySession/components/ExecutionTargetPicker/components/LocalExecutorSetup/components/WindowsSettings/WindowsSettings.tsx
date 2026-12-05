import { Text } from "@/components/atoms/Text/Text";
import { CommandBlock } from "../CommandBlock/CommandBlock";

interface Props {
  command: string;
}

export function WindowsSettings({ command }: Props) {
  return (
    <div className="mb-4">
      <Text variant="body-sm" weight="medium" tone="emphasis">
        Point the app at this AutoGPT
      </Text>
      <Text variant="small" tone="secondary" className="mt-1 break-words">
        The app connects to the hosted AutoGPT unless a settings file names
        another. Before you open it, run this in PowerShell. It writes that file
        (%APPDATA%\autogpt-local-executor\config.toml), in the place of one that
        is there.
      </Text>
      <CommandBlock command={command} className="mt-2" />
    </div>
  );
}
