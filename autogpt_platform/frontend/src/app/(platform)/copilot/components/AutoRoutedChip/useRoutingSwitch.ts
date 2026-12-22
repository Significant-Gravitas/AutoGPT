import { toast } from "@/components/molecules/Toast/use-toast";
import { useAutoRoutingSetting } from "@/services/auto-routing/useAutoRoutingSetting";

export function useRoutingSwitch() {
  const { isAvailable, isEnabled, isSaving, setEnabled } =
    useAutoRoutingSetting();

  async function toggleRouting() {
    const isTurningOn = !isEnabled;
    if (!(await setEnabled(isTurningOn))) return;
    toast(
      isTurningOn
        ? { title: "Automatic routing is on" }
        : {
            title: "Automatic routing is off",
            description:
              "New chats stay with Otto. Turn it back on in Settings, under Account.",
          },
    );
  }

  return { isAvailable, isEnabled, isSaving, toggleRouting };
}
