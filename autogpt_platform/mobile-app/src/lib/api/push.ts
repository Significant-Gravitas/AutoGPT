import { apiRequest } from "./client";

/** `MobilePushDeviceRequest` in backend/api/features/push/model.py. */
export interface DeviceRegistration {
  expo_push_token: string;
  platform: "ios" | "android";
  app_version: string | null;
  show_previews: boolean;
}

export function registerDevice(device: DeviceRegistration) {
  return apiRequest<void>("/api/push/devices", {
    method: "POST",
    body: {
      expo_push_token: device.expo_push_token,
      platform: device.platform,
      app_version: device.app_version,
      show_previews: device.show_previews,
    },
  });
}

export function removeDevice(expoPushToken: string) {
  return apiRequest<void>("/api/push/devices", {
    method: "DELETE",
    body: { expo_push_token: expoPushToken },
  });
}
