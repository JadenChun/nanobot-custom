import { describe, expect, it } from "vitest";
import {
  CdpFilter,
  type CdpRequest,
  ERROR_INVALID_PARAMS,
  ERROR_METHOD_NOT_ALLOWED,
  ERROR_SESSION_NOT_FOUND,
  ERROR_USER_CONTROL,
  EXPLICITLY_REFUSED,
  type InboundDecision,
  MAX_MESSAGE_BYTES,
} from "../src/main/browser/cdp-filter";

const OWN = "OWN-PAGE";

function make(options: { control?: { held: boolean }; allow?: (url: string) => boolean } = {}) {
  const control = options.control ?? { held: false };
  return {
    control,
    filter: new CdpFilter({
      ownTargetId: OWN,
      urlAllowed: options.allow ?? ((url) => url.startsWith("https://")),
      isUserControlled: () => control.held,
    }),
  };
}

const send = (
  filter: CdpFilter,
  method: string,
  params?: unknown,
  extra: Record<string, unknown> = {},
): InboundDecision => filter.inbound(JSON.stringify({ id: 1, method, params, ...extra }));

const refusal = (decision: InboundDecision) => {
  expect(decision.action).toBe("reply");
  if (decision.action !== "reply") throw new Error("not a reply");
  return JSON.parse(decision.response) as { id: number; error: { code: number; message: string } };
};

const forwarded = (decision: InboundDecision): CdpRequest => {
  expect(decision.action).toBe("forward");
  if (decision.action !== "forward") throw new Error("not forwarded");
  return decision.request;
};

/** Attach the agent to a child session the way auto-attach does. */
function attachChild(filter: CdpFilter, session = "S1", target = "CHILD-1", type = "iframe") {
  send(filter, "Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });
  return filter.event("Target.attachedToTarget", {
    sessionId: session,
    targetInfo: { targetId: target, type },
    waitingForDebugger: false,
  });
}

describe("cdp filter: methods", () => {
  it.each([
    "Accessibility.getFullAXTree",
    "DOM.getDocument",
    "Runtime.evaluate",
    "Page.captureScreenshot",
    "Input.dispatchMouseEvent",
    "Network.enable",
    "Browser.getVersion",
    "Target.getTargets",
  ])("allows_%s", (method) => {
    const request = forwarded(send(make().filter, method, {}));
    expect(request.method).toBe(method);
  });

  it("allows_safe_create_isolated_world", () => {
    const { filter } = make();
    expect(
      forwarded(send(filter, "Page.createIsolatedWorld", { frameId: "F1" })).method,
    ).toBe("Page.createIsolatedWorld");
    expect(
      forwarded(
        send(filter, "Page.createIsolatedWorld", {
          frameId: "F1",
          worldName: "agent-browser-click",
          grantUniveralAccess: false,
        }),
      ).method,
    ).toBe("Page.createIsolatedWorld");
  });

  it.each([
    {},
    { frameId: "" },
    { frameId: 123 },
    { frameId: "F1", worldName: 123 },
    { frameId: "F1", grantUniveralAccess: true },
    { frameId: "F1", grantUniveralAccess: "true" },
    { frameId: "F1", grantUniversalAccess: true },
  ])("refuses_invalid_create_isolated_world_%j", (params) => {
    expect(refusal(send(make().filter, "Page.createIsolatedWorld", params)).error.code).toBe(
      ERROR_INVALID_PARAMS,
    );
  });

  it.each(EXPLICITLY_REFUSED)("refuses_%s_by_name", (method) => {
    const error = refusal(send(make().filter, method, {})).error;
    expect(error.code).toBe(ERROR_METHOD_NOT_ALLOWED);
  });

  it.each(["Emulation.setDeviceMetricsOverride", "Security.disable", "Browser.close", "Made.up"])(
    "refuses_unlisted_method_%s",
    (method) => {
      expect(refusal(send(make().filter, method, {})).error.code).toBe(ERROR_METHOD_NOT_ALLOWED);
    },
  );

  it("keeps_the_request_id_in_every_refusal", () => {
    const decision = make().filter.inbound(JSON.stringify({ id: 77, method: "Storage.x" }));
    expect(refusal(decision).id).toBe(77);
  });

  it("drops_messages_without_a_usable_id", () => {
    const { filter } = make();
    for (const raw of ["not json", "[]", "null", '{"method":"Runtime.evaluate"}', '{"id":"1"}']) {
      expect(filter.inbound(raw).action, raw).toBe("drop");
    }
  });

  it("rejects_malformed_method_and_params", () => {
    const { filter } = make();
    expect(refusal(filter.inbound('{"id":1,"method":5}')).error.code).toBe(ERROR_INVALID_PARAMS);
    expect(refusal(send(filter, "Runtime.evaluate", [])).error.code).toBe(ERROR_INVALID_PARAMS);
    expect(refusal(send(filter, "Runtime.evaluate", "x")).error.code).toBe(ERROR_INVALID_PARAMS);
  });

  it("drops_a_message_over_the_size_limit", () => {
    const big = "x".repeat(MAX_MESSAGE_BYTES);
    expect(send(make().filter, "Runtime.evaluate", { expression: big }).action).toBe("drop");
  });
});

describe("cdp filter: navigation", () => {
  it("checks_page_navigate_against_the_url_rules", () => {
    const { filter } = make();
    expect(forwarded(send(filter, "Page.navigate", { url: "https://example.com/" })).method).toBe(
      "Page.navigate",
    );
    for (const url of ["file:///etc/passwd", "http://127.0.0.1:1/", "javascript:1", 5, undefined]) {
      expect(refusal(send(filter, "Page.navigate", { url })).error.code, String(url)).toBe(
        ERROR_INVALID_PARAMS,
      );
    }
  });

  it("requires_an_integer_history_entry", () => {
    const { filter } = make();
    expect(forwarded(send(filter, "Page.navigateToHistoryEntry", { entryId: 3 })).method).toBe(
      "Page.navigateToHistoryEntry",
    );
    expect(refusal(send(filter, "Page.navigateToHistoryEntry", { entryId: "3" })).error.code).toBe(
      ERROR_INVALID_PARAMS,
    );
  });
});

describe("cdp filter: targets and sessions", () => {
  it("refuses_attach_to_a_foreign_target", () => {
    const { filter } = make();
    const attach = (targetId: string) =>
      send(filter, "Target.attachToTarget", { targetId, flatten: true });
    expect(forwarded(attach(OWN)).params.targetId).toBe(OWN);
    expect(refusal(attach("CHAT-WINDOW")).error.message).toContain("foreign target");
  });

  it("requires_flattened_sessions", () => {
    const { filter } = make();
    expect(refusal(send(filter, "Target.attachToTarget", { targetId: OWN })).error.code).toBe(
      ERROR_INVALID_PARAMS,
    );
    expect(
      refusal(send(filter, "Target.setAutoAttach", { autoAttach: true, flatten: false })).error.code,
    ).toBe(ERROR_INVALID_PARAMS);
  });

  it("refuses_get_target_info_for_a_foreign_target", () => {
    const { filter } = make();
    expect(forwarded(send(filter, "Target.getTargetInfo", {})).method).toBe("Target.getTargetInfo");
    expect(forwarded(send(filter, "Target.getTargetInfo", { targetId: OWN })).method).toBe(
      "Target.getTargetInfo",
    );
    expect(refusal(send(filter, "Target.getTargetInfo", { targetId: "OTHER" })).error.code).toBe(
      ERROR_INVALID_PARAMS,
    );
  });

  it("lists_only_the_views_own_targets", () => {
    const { filter } = make();
    attachChild(filter);
    const request = forwarded(send(filter, "Target.getTargets", {}));
    const reply = filter.response(request, {
      result: {
        targetInfos: [
          { targetId: OWN, type: "page" },
          { targetId: "CHAT-WINDOW", type: "page", title: "KOHAKU CHAT" },
          { targetId: "OTHER-VIEW", type: "page" },
          { targetId: "CHILD-1", type: "iframe" },
        ],
      },
    });
    const ids = (JSON.parse(reply ?? "{}") as { result: { targetInfos: { targetId: string }[] } })
      .result.targetInfos.map((info) => info.targetId);
    expect(ids).toEqual([OWN, "CHILD-1"]);
  });

  it("does_not_return_target_info_that_names_another_target", () => {
    const { filter } = make();
    const request = forwarded(send(filter, "Target.getTargetInfo", {}));
    expect(filter.response(request, { result: { targetInfo: { targetId: "CHAT-WINDOW" } } })).toBeNull();
    expect(filter.response(request, { result: { targetInfo: { targetId: OWN } } })).not.toBeNull();
  });

  it("refuses_a_command_for_a_session_it_did_not_create", () => {
    const { filter } = make();
    const error = refusal(send(filter, "Runtime.evaluate", {}, { sessionId: "FOREIGN" })).error;
    expect(error.code).toBe(ERROR_SESSION_NOT_FOUND);
  });

  it("accepts_commands_in_a_session_learned_from_attach", () => {
    const { filter } = make();
    const attach = forwarded(send(filter, "Target.attachToTarget", { targetId: OWN, flatten: true }));
    filter.response(attach, { result: { sessionId: "S-OWN" } });
    const request = forwarded(send(filter, "Runtime.evaluate", {}, { sessionId: "S-OWN" }));
    expect(request.sessionId).toBe("S-OWN");
    expect(filter.sessionIds).toEqual(["S-OWN"]);
  });

  it("detaches_only_sessions_it_knows", () => {
    const { filter } = make();
    attachChild(filter, "S1");
    expect(refusal(send(filter, "Target.detachFromTarget", { sessionId: "NOPE" })).error.code).toBe(
      ERROR_INVALID_PARAMS,
    );
    const request = forwarded(send(filter, "Target.detachFromTarget", { sessionId: "S1" }));
    filter.response(request, { result: {} });
    expect(filter.sessionIds).toEqual([]);
  });
});

describe("cdp filter: events", () => {
  it("passes_page_events_and_session_events", () => {
    const { filter } = make();
    attachChild(filter, "S1");
    expect(filter.event("Page.frameNavigated", { frame: {} })).toContain("Page.frameNavigated");
    expect(filter.event("Runtime.consoleAPICalled", {}, "S1")).toContain('"sessionId":"S1"');
  });

  it("drops_events_for_unknown_sessions", () => {
    expect(make().filter.event("Runtime.consoleAPICalled", {}, "FOREIGN")).toBeNull();
  });

  it("hides_foreign_pages_that_are_created_or_attached", () => {
    const { filter } = make();
    const foreign = { targetId: "CHAT-WINDOW", type: "page", title: "KOHAKU CHAT" };
    expect(filter.event("Target.targetCreated", { targetInfo: foreign })).toBeNull();
    expect(filter.event("Target.targetInfoChanged", { targetInfo: foreign })).toBeNull();
    expect(filter.event("Target.targetDestroyed", { targetId: "CHAT-WINDOW" })).toBeNull();
    expect(filter.event("Target.targetCrashed", { targetId: "CHAT-WINDOW" })).toBeNull();
    expect(
      filter.event("Target.attachedToTarget", { sessionId: "X", targetInfo: foreign }),
    ).toBeNull();
    expect(filter.sessionIds).toEqual([]);
  });

  it("does_not_treat_a_foreign_page_as_an_auto_attached_child", () => {
    const { filter } = make();
    send(filter, "Target.setAutoAttach", { autoAttach: true, flatten: true });
    const page = { targetId: "OTHER-VIEW", type: "page" };
    expect(filter.event("Target.attachedToTarget", { sessionId: "X", targetInfo: page })).toBeNull();
  });

  it("does_not_auto_attach_children_before_the_agent_asked_for_it", () => {
    const { filter } = make();
    const child = { targetId: "C", type: "iframe" };
    expect(filter.event("Target.attachedToTarget", { sessionId: "X", targetInfo: child })).toBeNull();
  });

  it("serves_the_views_own_target_and_its_children", () => {
    const { filter } = make();
    const own = filter.event("Target.attachedToTarget", {
      sessionId: "S-OWN",
      targetInfo: { targetId: OWN, type: "page" },
    });
    expect(own).toContain("S-OWN");
    expect(attachChild(filter, "S2", "CHILD-2", "worker")).toContain("CHILD-2");
    expect(filter.sessionIds.sort()).toEqual(["S-OWN", "S2"]);
    expect(filter.event("Target.targetCreated", { targetInfo: { targetId: "CHILD-2" } })).not.toBeNull();
  });

  it("accepts_a_child_attached_under_an_owned_session", () => {
    const { filter } = make();
    attachChild(filter, "S1");
    const nested = filter.event(
      "Target.attachedToTarget",
      { sessionId: "S2", targetInfo: { targetId: "NESTED", type: "iframe" } },
      "S1",
    );
    expect(nested).not.toBeNull();
    expect(filter.sessionIds.sort()).toEqual(["S1", "S2"]);
  });

  it("forgets_a_session_when_it_detaches", () => {
    const { filter } = make();
    attachChild(filter, "S1");
    expect(filter.event("Target.detachedFromTarget", { sessionId: "S1" })).not.toBeNull();
    expect(filter.event("Target.detachedFromTarget", { sessionId: "S1" })).toBeNull();
    expect(filter.sessionIds).toEqual([]);
  });

  it("drops_non_flattened_target_messages", () => {
    const { filter } = make();
    expect(filter.event("Target.receivedMessageFromTarget", { sessionId: "S", message: "{}" })).toBeNull();
    expect(filter.event("Target.somethingNew", {})).toBeNull();
  });
});

describe("cdp filter: user control", () => {
  it("refuses_every_command_including_reads_while_the_user_holds_control", () => {
    const { filter, control } = make();
    control.held = true;
    for (const method of [
      "Runtime.evaluate",
      "Accessibility.getFullAXTree",
      "Page.captureScreenshot",
      "Page.createIsolatedWorld",
      "Input.insertText",
    ]) {
      expect(refusal(send(filter, method, {})).error, method).toMatchObject({
        code: ERROR_USER_CONTROL,
        message: "user_has_control",
      });
    }
  });

  it("answers_user_control_before_session_and_method_checks", () => {
    const { filter, control } = make();
    control.held = true;
    expect(refusal(send(filter, "Storage.x", {}, { sessionId: "FOREIGN" })).error.code).toBe(
      ERROR_USER_CONTROL,
    );
  });

  it("stops_forwarding_events_and_pending_results", () => {
    const { filter, control } = make();
    const request = forwarded(send(filter, "Runtime.evaluate", { expression: "document.title" }));
    expect(filter.event("Page.frameNavigated", {})).not.toBeNull();
    control.held = true;
    expect(filter.event("Page.frameNavigated", {})).toBeNull();
    expect(filter.response(request, { result: { result: { value: "typed password" } } })).toBeNull();
  });

  it("serves_again_after_the_user_hands_control_back", () => {
    const { filter, control } = make();
    control.held = true;
    refusal(send(filter, "Runtime.evaluate", {}));
    control.held = false;
    expect(forwarded(send(filter, "Runtime.evaluate", {})).method).toBe("Runtime.evaluate");
  });
});

describe("cdp filter: responses", () => {
  it("passes_results_and_errors_with_the_session_id", () => {
    const { filter } = make();
    attachChild(filter, "S1");
    const request = forwarded(send(filter, "Runtime.evaluate", {}, { sessionId: "S1" }));
    expect(JSON.parse(filter.response(request, { result: { ok: 1 } }) ?? "")).toEqual({
      id: 1,
      result: { ok: 1 },
      sessionId: "S1",
    });
    expect(
      JSON.parse(filter.response(request, { error: { code: -32000, message: "boom" } }) ?? ""),
    ).toEqual({ id: 1, error: { code: -32000, message: "boom" }, sessionId: "S1" });
  });
});
