import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import type { GoogleDrivePickerConfig } from "@/lib/autogpt-server-api/types";
import { cn } from "@/lib/utils";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import React, { useCallback } from "react";
import { GoogleDrivePicker } from "./GoogleDrivePicker";
import { isValidFile } from "./helpers";

export interface Props {
  config: GoogleDrivePickerConfig;
  value: any;
  onChange: (value: any) => void;
  error?: string;
  className?: string;
  showRemoveButton?: boolean;
  connectOffReason?: string | null;
}

export function GoogleDrivePickerInput({
  config,
  value,
  onChange,
  error,
  className,
  showRemoveButton = true,
  connectOffReason,
}: Props) {
  const [pickerError, setPickerError] = React.useState<string | null>(null);
  const isMultiSelect = config.multiselect || false;
  const hasAutoCredentials = !!config.auto_credentials;

  // Strip _credentials_id from value for display purposes
  // Only show files section when there are valid file objects
  const currentFiles = React.useMemo(() => {
    if (isMultiSelect) {
      if (!Array.isArray(value)) return [];
      return value.filter(isValidFile);
    }
    if (!value || !isValidFile(value)) return [];
    return [value];
  }, [value, isMultiSelect]);

  const handlePicked = useCallback(
    (files: any[], credentialId?: string) => {
      // Clear any previous picker errors
      setPickerError(null);

      // Convert to GoogleDriveFile format
      const convertedFiles = files.map((f) => {
        const file: any = {
          id: f.id,
          name: f.name,
          mimeType: f.mimeType,
          url: f.url,
          iconUrl: f.iconUrl,
          isFolder: f.mimeType === "application/vnd.google-apps.folder",
        };

        // Include _credentials_id when auto_credentials is configured
        if (hasAutoCredentials && credentialId) {
          file._credentials_id = credentialId;
        }

        return file;
      });

      // Store based on multiselect mode
      const newValue = isMultiSelect ? convertedFiles : convertedFiles[0];
      onChange(newValue);
    },
    [isMultiSelect, onChange, hasAutoCredentials],
  );

  const handleRemoveFile = useCallback(
    (idx: number) => {
      if (isMultiSelect) {
        const newFiles = currentFiles.filter((_: any, i: number) => i !== idx);
        onChange(newFiles);
      } else {
        onChange(null);
      }
    },
    [isMultiSelect, currentFiles, onChange],
  );

  const handleError = useCallback((error: any) => {
    console.error("Google Drive Picker error:", error);
    setPickerError(error instanceof Error ? error.message : String(error));
  }, []);

  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <div className="mb-4">
        {/* Picker Button */}
        <GoogleDrivePicker
          multiselect={config.multiselect || false}
          views={config.allowed_views || ["DOCS"]}
          scopes={
            config.scopes || ["https://www.googleapis.com/auth/drive.file"]
          }
          disabled={false}
          connectOffReason={connectOffReason}
          requirePlatformCredentials={hasAutoCredentials}
          onPicked={handlePicked}
          onCanceled={() => {
            // User canceled - no action needed
          }}
          onError={handleError}
        />
      </div>

      {/* Display Selected Files */}
      {currentFiles.length > 0 && (
        <div className="mb-8 space-y-1">
          {currentFiles.map((file: any, idx: number) => (
            <div
              key={file.id || idx}
              className={cn(
                "flex items-center gap-2",
                showRemoveButton
                  ? "justify-between rounded-md border border-border-strong bg-surface-muted px-3 py-2 text-body"
                  : "text-body text-foreground-secondary",
              )}
            >
              <div className="flex items-center gap-2 overflow-hidden">
                {file.iconUrl && (
                  // eslint-disable-next-line @next/next/no-img-element -- remote URL from any host, which next/image would need configured
                  <img
                    src={file.iconUrl}
                    alt=""
                    className="h-4 w-4 flex-shrink-0"
                  />
                )}
                <span className="truncate" title={file.name}>
                  {file.name || file.id}
                </span>
              </div>

              {showRemoveButton && (
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-6 w-6 flex-shrink-0"
                  onClick={() => handleRemoveFile(idx)}
                >
                  <Icon aria-hidden icon={Cancel01Icon} className="h-3 w-3" />
                </Button>
              )}
            </div>
          ))}
        </div>
      )}

      {/* Error Messages */}
      {error && (
        <Text variant="body" leading="5" as="span" tone="error">
          {error}
        </Text>
      )}
      {pickerError && (
        <Text variant="body" leading="5" as="span" tone="error">
          {pickerError}
        </Text>
      )}
    </div>
  );
}
