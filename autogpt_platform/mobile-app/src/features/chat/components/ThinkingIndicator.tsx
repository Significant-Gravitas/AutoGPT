import { useState } from "react";
import { Text } from "react-native";
import Animated, { FadeIn, useReducedMotion } from "react-native-reanimated";

import { createStyles } from "@/lib/theme";
import { useMountEffect } from "@/lib/useMountEffect";

import type { VisibleStepKind } from "../steps";
import { pickThinkingPhrase, THINKING_ROTATE_MS } from "../thinkingPhrases";

interface Props {
  activeKind?: VisibleStepKind | null;
}

/** A single softly pulsing status line while the reply is being prepared. */
export function ThinkingIndicator({ activeKind = null }: Props) {
  const styles = useStyles();
  const reduceMotion = useReducedMotion();
  const [tick, setTick] = useState(0);
  const [cycle, setCycle] = useState(() => {
    const phrase = pickThinkingPhrase(activeKind, new Set());
    return { tick: 0, phrase, shown: new Set([phrase]) };
  });

  if (cycle.tick !== tick) {
    const phrase = pickThinkingPhrase(activeKind, cycle.shown, cycle.phrase);
    const shown = new Set(cycle.shown);
    if (shown.has(phrase)) shown.clear();
    shown.add(phrase);
    setCycle({ tick, phrase, shown });
  }

  useMountEffect(() => {
    const timer = setInterval(() => setTick((count) => count + 1), THINKING_ROTATE_MS);
    return () => clearInterval(timer);
  });

  return (
    <Animated.View
      accessible
      accessibilityLiveRegion="polite"
      style={[styles.container, reduceMotion ? undefined : pulse]}
    >
      <Animated.View
        key={cycle.phrase}
        entering={reduceMotion ? undefined : FadeIn.duration(260)}
      >
        <Text numberOfLines={1} ellipsizeMode="tail" style={styles.text}>
          {cycle.phrase}
        </Text>
      </Animated.View>
    </Animated.View>
  );
}

const pulse = {
  animationName: {
    from: { opacity: 0.35 },
    to: { opacity: 1 },
  },
  animationDuration: "1100ms",
  animationIterationCount: "infinite",
  animationDirection: "alternate",
  animationTimingFunction: "ease-in-out",
} as const;

const useStyles = createStyles((colors) => ({
  container: {
    paddingVertical: 2,
  },
  text: {
    fontSize: 14,
    fontWeight: "400",
    lineHeight: 20,
    color: colors.textSecondary,
  },
}));
