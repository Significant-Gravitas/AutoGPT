"use client";

import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useCanDeleteAccount } from "@/components/organisms/DeleteAccountFlow/useCanDeleteAccount";
import { useConsentManagerConfigured } from "@/services/consent/useConsent";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

import { AccountCard } from "./components/AccountCard/AccountCard";
import { AutoRoutingCard } from "./components/AutoRoutingCard/AutoRoutingCard";
import { BrowserNotificationsCard } from "./components/BrowserNotificationsCard/BrowserNotificationsCard";
import { NotificationsCard } from "./components/NotificationsCard/NotificationsCard";
import { PreferencesHeader } from "./components/PreferencesHeader/PreferencesHeader";
import { CookieSettingsCard } from "./components/CookieSettingsCard/CookieSettingsCard";
import { DeleteAccountCard } from "./components/DeleteAccountCard/DeleteAccountCard";
import { PreferencesSkeleton } from "./components/PreferencesSkeleton/PreferencesSkeleton";
import { SaveBar } from "./components/SaveBar/SaveBar";
import { TimezoneCard } from "./components/TimezoneCard/TimezoneCard";
import { usePreferencesPage } from "./usePreferencesPage";

export default function SettingsPreferencesPage() {
  const {
    user,
    isLoading,
    isError,
    error,
    refetch,
    formState,
    dirty,
    isSaving,
    setTimezone,
    setBriefingFrequency,
    setAlertsEnabled,
    setStoreVerdictsEnabled,
    discardChanges,
    savePreferences,
  } = usePreferencesPage();

  const showNotifications = useGetFlag(Flag.SETTINGS_NOTIFICATIONS);
  const showAccountDeletion = useCanDeleteAccount();
  const showCookieSettings = useConsentManagerConfigured();
  const browserCardIndex = showNotifications ? 3 : 2;
  const deleteCardIndex = browserCardIndex + (showCookieSettings ? 2 : 1);

  if (isError) {
    return (
      <ErrorCard
        context="settings"
        responseError={
          error ? { detail: (error as { detail?: string }).detail } : undefined
        }
        onRetry={() => {
          void refetch();
        }}
      />
    );
  }

  if (isLoading || !user) {
    return <PreferencesSkeleton />;
  }

  return (
    <div className="flex flex-col gap-6 pb-8">
      <PreferencesHeader />

      <AccountCard user={user} index={0} />

      <TimezoneCard
        value={formState.timezone}
        onChange={setTimezone}
        index={1}
      />

      <AutoRoutingCard index={2} />

      {showNotifications ? (
        <NotificationsCard
          values={formState.notifications}
          onBriefingFrequencyChange={setBriefingFrequency}
          onAlertsChange={setAlertsEnabled}
          onStoreVerdictsChange={setStoreVerdictsEnabled}
          index={2}
        />
      ) : null}

      <BrowserNotificationsCard index={browserCardIndex} />

      {showCookieSettings ? (
        <CookieSettingsCard index={browserCardIndex + 1} />
      ) : null}

      {showAccountDeletion ? (
        <DeleteAccountCard index={deleteCardIndex} />
      ) : null}

      <SaveBar
        visible={dirty}
        saving={isSaving}
        onDiscard={discardChanges}
        onSave={savePreferences}
      />
    </div>
  );
}
