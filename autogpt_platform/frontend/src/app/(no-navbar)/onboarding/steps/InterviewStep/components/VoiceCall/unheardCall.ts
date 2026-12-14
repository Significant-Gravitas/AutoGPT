// Whether the person's last call heard nothing from them, kept in the
// browser so a reload still checks the microphone before the next call.
// Storage that is unavailable keeps nothing, and every call starts as usual.

const UNHEARD_KEY = "autogpt:onboarding-voice-unheard";

export function rememberUnheardCall(userId: string | null) {
  if (!userId) return;
  try {
    localStorage.setItem(UNHEARD_KEY, userId);
  } catch {
    // Nothing kept: the next call starts without the check.
  }
}

export function forgetUnheardCall() {
  try {
    localStorage.removeItem(UNHEARD_KEY);
  } catch {
    // Nothing was kept.
  }
}

export function isUnheardCall(userId: string | null) {
  if (!userId) return false;
  try {
    return localStorage.getItem(UNHEARD_KEY) === userId;
  } catch {
    return false;
  }
}
