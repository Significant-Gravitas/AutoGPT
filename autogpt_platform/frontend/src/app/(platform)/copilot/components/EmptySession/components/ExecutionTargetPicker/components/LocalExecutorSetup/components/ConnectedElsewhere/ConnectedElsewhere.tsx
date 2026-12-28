import { Text } from "@/components/atoms/Text/Text";
import { Collapsible } from "@/components/molecules/Collapsible/Collapsible";
import { CommandBlock } from "../CommandBlock/CommandBlock";
import { ControlName } from "../ControlName/ControlName";

interface Props {
  command: string;
}

// The download is the same file for every AutoGPT and says nothing of which
// one it is for. On a PC whose settings file names another, the app goes on
// connecting to that one until the file names this one.
export function ConnectedElsewhere({ command }: Props) {
  return (
    <Collapsible
      trigger={
        <Text as="span" variant="small" weight="medium" tone="emphasis">
          Connected this PC to another AutoGPT before?
        </Text>
      }
      className="mt-3"
    >
      <Text variant="small" tone="secondary" className="break-words">
        The app connects to the AutoGPT its settings file names, which on this
        PC may still be the other one. Before you open the app, run this in
        PowerShell. It writes this AutoGPT&apos;s address into that file
        (%APPDATA%\autogpt-local-executor\config.toml) and keeps anything else
        that is in it.
      </Text>
      <CommandBlock command={command} className="mt-2" />
      <Text variant="small" tone="secondary" className="mt-2">
        If the app is already running, choose <ControlName>Quit</ControlName> in
        its icon&apos;s menu, then open it again.
      </Text>
    </Collapsible>
  );
}
