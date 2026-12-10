import NextLink from "next/link";
import { useCopilotUIStore } from "../../../store";
import { pageArtifactRef } from "../pageLinks";

interface Props {
  pageID: string;
  label?: string;
}

/** A link to one of the user's pages in a chat reply: a plain click opens it in
 *  the panel, as its card does; any other click goes to the page. */
export function PageLink({ pageID, label }: Props) {
  const openArtifact = useCopilotUIStore((s) => s.openArtifact);
  const artifact = pageArtifactRef(pageID, label || "Page");

  function handleClick(event: React.MouseEvent<HTMLAnchorElement>) {
    if (event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
      return;
    event.preventDefault();
    openArtifact(artifact);
  }

  return (
    <NextLink
      href={artifact.sourceUrl}
      onClick={handleClick}
      data-streamdown="link"
      // Streamdown's own link look; doubled to outrank the chat's `[&_a]` colour.
      className="font-medium [&&]:text-action [&&]:underline"
    >
      {label}
    </NextLink>
  );
}
