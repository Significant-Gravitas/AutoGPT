import type { ChatImageSource } from "./helpers";
import { WebImage } from "./components/WebImage";
import { WorkspaceImage } from "./components/WorkspaceImage";

interface Props {
  source: ChatImageSource;
  label: string;
}

/** An image in a reply: shown inline, full screen on a tap. */
export function ChatImage({ source, label }: Props) {
  if (source.kind === "workspace") {
    return <WorkspaceImage fileID={source.fileID} label={label} />;
  }
  return <WebImage uri={source.uri} host={source.host} label={label} />;
}
