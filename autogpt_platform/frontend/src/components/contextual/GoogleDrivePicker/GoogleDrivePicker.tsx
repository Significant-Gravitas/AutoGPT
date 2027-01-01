"use client";

import { Button } from "@/components/atoms/Button/Button";
import { CredentialsInput } from "@/components/contextual/CredentialsInput/CredentialsInput";
import { OwnConnectionsOnly } from "@/components/contextual/CredentialsInput/run-place/RunPlaceProvider";
import {
  Props as BaseProps,
  useGoogleDrivePicker,
} from "./useGoogleDrivePicker";
import { FolderOpenIcon, Loading03Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

export interface Props extends BaseProps {
  // Why no account can be connected now. A connected one still picks files.
  connectOffReason?: string | null;
}

/** Our server opens Drive with the person's own sign-in only, also in a team's
 *  workflow. */
export function GoogleDrivePicker(props: Props) {
  return (
    <OwnConnectionsOnly>
      <OwnDrivePicker {...props} />
    </OwnConnectionsOnly>
  );
}

function OwnDrivePicker(props: Props) {
  const {
    credentials,
    hasGoogleOAuth,
    isAuthInProgress,
    isLoading,
    handleOpenPicker,
    selectedCredential,
    setSelectedCredential,
  } = useGoogleDrivePicker(props);

  if (!credentials || credentials.isLoading) {
    return <Icon icon={Loading03Icon} spin className="size-6" />;
  }

  if (!hasGoogleOAuth) {
    return (
      <CredentialsInput
        schema={credentials.schema}
        selectedCredentials={selectedCredential}
        onSelectCredentials={setSelectedCredential}
        connectOffReason={props.connectOffReason}
      />
    );
  }

  const hasMultipleCredentials =
    credentials.savedCredentials && credentials.savedCredentials.length > 1;

  return (
    <div className="flex flex-col gap-2">
      {hasMultipleCredentials && (
        <CredentialsInput
          schema={credentials.schema}
          selectedCredentials={selectedCredential}
          onSelectCredentials={setSelectedCredential}
          connectOffReason={props.connectOffReason}
        />
      )}
      <Button
        size="small"
        type="button"
        onClick={handleOpenPicker}
        disabled={props.disabled || isLoading || isAuthInProgress}
      >
        <Icon icon={FolderOpenIcon} className="size-4" />
        {props.buttonText || "Choose file(s) from Google Drive"}
      </Button>
    </div>
  );
}
