import { createContext, useContext } from "react";

import type { GoalPlanStep } from "@/lib/types";

/**
 * The agent's current plan for this chat, from the latest `goal_state` snapshot.
 *
 * Provided around the main thread only. Child transcripts and other surfaces
 * that render activity folds get `null`, so a parent plan never shows there.
 */
export const LivePlanContext = createContext<readonly GoalPlanStep[] | null>(null);

export function useLivePlan(): readonly GoalPlanStep[] | null {
  return useContext(LivePlanContext);
}
