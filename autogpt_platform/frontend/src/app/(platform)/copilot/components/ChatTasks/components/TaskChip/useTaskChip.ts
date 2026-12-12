import { useTaskChipStore } from "../../taskChipStore";

export function useTaskChip(sessionId: string) {
  const chip = useTaskChipStore((state) => state.chips[sessionId] ?? null);
  const askJump = useTaskChipStore((state) => state.askJump);

  function handleJump() {
    if (chip) askJump(sessionId, chip.taskId);
  }

  return { chip, handleJump };
}
