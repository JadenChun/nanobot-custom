import type { GoalPlanStep, UIMessage } from "@/lib/types";

import { safeActivityDetail } from "./activity-text";

/** Longest direction phrase the working header shows before truncating. */
const DIRECTION_MAX_CHARS = 96;

/**
 * Where the running turn is headed, in the agent's own words.
 *
 * The in-progress plan step when a plan exists, otherwise the last sentence of
 * the agent's latest finished progress note. The individual step running now is
 * left to the activity rows below the header.
 */
export function describeWorkingDirection(
  messages: UIMessage[],
  plan?: readonly GoalPlanStep[] | null,
  fallbackNote?: string,
): string | undefined {
  const planStep = plan?.find((item) => item.status === "in_progress")?.step;
  if (planStep) return safeActivityDetail(planStep, DIRECTION_MAX_CHARS);
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message.activityKind !== "model" || message.isStreaming) continue;
    const sentence = lastSentence(message.content);
    if (sentence) return sentence;
  }
  if (fallbackNote) {
    const sentence = lastSentence(fallbackNote);
    if (sentence) return sentence;
  }
  return undefined;
}

/**
 * The note's last sentence. The app prompt asks the agent to end a progress note
 * with its direction, so a longer note that first reports findings still works.
 */
export function lastSentence(markdown: string): string | undefined {
  const text = markdown
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/!?\[([^\]]*)]\([^)]*\)/g, "$1")
    .replace(/^\s{0,3}(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s?)/gm, "")
    .replace(/[*_~]+/g, "")
    .trim();
  if (!text) return undefined;
  const paragraphs = text.split(/\n\s*\n/).map((part) => part.replace(/\s+/g, " ").trim());
  const paragraph = paragraphs.filter(Boolean).pop() ?? "";
  // Split on sentence ends without lookbehind (older WebKit builds lack it).
  const sentences = paragraph.match(/[^.!?。！？]+(?:[.!?。！？]+|$)/g) ?? [paragraph];
  const sentence = sentences
    .map((part) => part.trim())
    .filter(Boolean)
    .pop()
    ?.replace(/[\s:：.。…]+$/u, "")
    .trim();
  if (!sentence) return undefined;
  return safeActivityDetail(sentence, DIRECTION_MAX_CHARS);
}
