import { Download01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { toast } from "@/components/molecules/Toast/use-toast";
import type { ArtifactRef } from "../../../store";
import { downloadArtifact } from "../downloadArtifact";

interface Props {
  artifact: ArtifactRef;
}

export function ArtifactNoPreview({ artifact }: Props) {
  function handleDownload() {
    downloadArtifact(artifact).catch(() => {
      toast({
        title: "Download failed",
        description: "Couldn't fetch the file.",
        variant: "destructive",
      });
    });
  }

  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-center">
      <Text variant="body" leading="5" as="p" tone="muted">
        This file can&apos;t be previewed here.
      </Text>
      <Button
        variant="secondary"
        size="small"
        leadingIcon={Download01Icon}
        onClick={handleDownload}
      >
        Download
      </Button>
    </div>
  );
}
