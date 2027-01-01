"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";

interface Props {
  hasUpdate?: boolean;
  latestVersion?: number;
  hasUnpublishedChanges?: boolean;
  currentVersion?: number;
  isUpdating?: boolean;
  onUpdate?: () => void;
  onPublish?: () => void;
  // Why nothing can be published now; the button is then off.
  publishOffReason?: string | null;
  onViewChanges?: () => void;
}

export function MarketplaceBanners({
  hasUpdate,
  latestVersion,
  hasUnpublishedChanges,
  isUpdating,
  onUpdate,
  onPublish,
  publishOffReason = null,
}: Props) {
  const renderUpdateBanner = () => {
    if (hasUpdate && latestVersion) {
      return (
        <div className="mb-6 rounded-lg bg-surface-muted p-4">
          <div className="flex flex-col gap-3">
            <div>
              <Text
                variant="large"
                weight="medium"
                tone="primary"
                className="mb-2"
              >
                Update available
              </Text>
              <Text variant="body" tone="body">
                You should update your workflow in order to get the latest /
                best results
              </Text>
            </div>
            {onUpdate && (
              <div className="flex justify-start">
                <Button size="small" onClick={onUpdate} disabled={isUpdating}>
                  {isUpdating ? "Updating..." : "Update workflow"}
                </Button>
              </div>
            )}
          </div>
        </div>
      );
    }
    return null;
  };

  const renderUnpublishedChangesBanner = () => {
    if (hasUnpublishedChanges) {
      return (
        <div className="mb-6 rounded-lg bg-surface-muted p-4">
          <div className="flex flex-col gap-3">
            <div>
              <Text
                variant="large"
                weight="medium"
                tone="primary"
                className="mb-2"
              >
                Unpublished changes
              </Text>
              <Text variant="body" tone="body">
                You&apos;ve made changes to this workflow that aren&apos;t
                published yet. Would you like to publish the latest version?
              </Text>
            </div>
            {onPublish && (
              <div className="flex justify-start">
                <ReadOnlyReasonTooltip reason={publishOffReason}>
                  <Button
                    size="small"
                    onClick={onPublish}
                    disabled={publishOffReason !== null}
                  >
                    Publish changes
                  </Button>
                </ReadOnlyReasonTooltip>
              </div>
            )}
          </div>
        </div>
      );
    }
    return null;
  };

  return (
    <>
      {renderUpdateBanner()}
      {renderUnpublishedChangesBanner()}
    </>
  );
}
