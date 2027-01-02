"use client";

import { useRef } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Badge } from "@/components/atoms/Badge/Badge";
import { useOAuthApps } from "./useOAuthApps";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import {
  Image01Icon,
  PowerIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

export function OAuthAppsSection() {
  const {
    oauthApps,
    isLoading,
    updatingAppId,
    uploadingAppId,
    handleToggleStatus,
    handleUploadLogo,
  } = useOAuthApps();

  const fileInputRefs = useRef<{ [key: string]: HTMLInputElement | null }>({});

  const handleFileChange = (
    appId: string,
    event: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.target.files?.[0];
    if (file) {
      handleUploadLogo(appId, file);
    }
    // Reset the input so the same file can be selected again
    event.target.value = "";
  };

  if (isLoading) {
    return (
      <div className="flex justify-center p-4">
        <LoadingSpinner size="large" />
      </div>
    );
  }

  if (oauthApps.length === 0) {
    return (
      <div className="py-8 text-center text-foreground-tertiary">
        <p>You don&apos;t have any OAuth applications.</p>
        <p className="mt-2 text-body">
          OAuth applications can currently <strong>not</strong> be registered
          via the API. Contact the system administrator to request an OAuth app
          registration.
        </p>
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      {oauthApps.map((app) => (
        <div
          key={app.id}
          data-testid="oauth-app-card"
          className="flex min-w-0 flex-col gap-4 overflow-hidden rounded-xl border bg-surface p-5"
        >
          {/* Header: Logo, Name, Status */}
          <div className="flex min-w-0 items-start gap-4">
            <div className="flex h-14 w-14 shrink-0 items-center justify-center overflow-hidden rounded-xl border bg-surface-hover text-foreground-tertiary">
              {app.logo_url ? (
                // eslint-disable-next-line @next/next/no-img-element -- the logo URL can be on any host
                <img
                  src={app.logo_url}
                  alt={`${app.name} logo`}
                  className="h-full w-full object-cover"
                />
              ) : (
                <Icon icon={Image01Icon} className="h-7 w-7" />
              )}
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex min-w-0 items-center gap-2">
                <h3
                  className="min-w-0 flex-1 truncate text-lead font-semibold"
                  title={app.name}
                >
                  {app.name}
                </h3>
                <Badge
                  className="shrink-0"
                  variant={app.is_active ? "success" : "error"}
                >
                  {app.is_active ? "Active" : "Disabled"}
                </Badge>
              </div>
              {app.description && (
                <p className="mt-1 line-clamp-2 text-body text-foreground-tertiary">
                  {app.description}
                </p>
              )}
            </div>
          </div>

          {/* Client ID */}
          <div className="min-w-0">
            <span className="text-caption font-medium text-foreground-tertiary">
              Client ID
            </span>
            <code
              data-testid="oauth-app-client-id"
              className="mt-1 block w-full truncate rounded-md border bg-surface-hover px-3 py-2 text-caption"
            >
              {app.client_id}
            </code>
          </div>

          {/* Footer: Created date and Actions */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
            <span className="text-caption text-foreground-tertiary">
              Created {new Date(app.created_at).toLocaleDateString()}
            </span>
            <div className="flex flex-wrap items-center gap-3">
              <Button
                variant={app.is_active ? "outline" : "primary"}
                size="small"
                onClick={() => handleToggleStatus(app.id, app.is_active)}
                loading={updatingAppId === app.id}
                leftIcon={<Icon icon={PowerIcon} className="h-4 w-4" />}
              >
                {app.is_active ? "Disable" : "Enable"}
              </Button>
              <input
                type="file"
                ref={(el) => {
                  fileInputRefs.current[app.id] = el;
                }}
                onChange={(e) => handleFileChange(app.id, e)}
                accept="image/jpeg,image/png,image/webp"
                className="hidden"
              />
              <Button
                variant="outline"
                size="small"
                onClick={() => fileInputRefs.current[app.id]?.click()}
                loading={uploadingAppId === app.id}
                leftIcon={<Icon icon={Upload01Icon} className="h-4 w-4" />}
              >
                {app.logo_url ? "Change " : "Upload "}Logo
              </Button>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
