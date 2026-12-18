import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ThreadComposer } from "@/components/thread/ThreadComposer";
import type { LiveTranscriptionHandle } from "@/lib/kohaku-client";

const live = vi.hoisted(() => ({
  onPartial: null as ((text: string) => void) | null,
  finish: null as null | { resolve: (text: string) => void },
  start: null as null | ((onPartial: (text: string) => void) => LiveTranscriptionHandle),
}));

vi.mock("@/lib/live-pcm", () => ({
  startPcmTap: () => ({ stop: vi.fn() }),
}));

vi.mock("@/providers/ClientProvider", () => ({
  useOptionalClient: () => ({
    client: {
      startLiveTranscription: (onPartial: (text: string) => void) => live.start!(onPartial),
    },
  }),
}));

function installLiveClient() {
  live.start = (onPartial) => {
    live.onPartial = onPartial;
    return {
      requestId: "live-1",
      isHealthy: () => true,
      push: () => true,
      finish: () => new Promise<string>((resolve) => {
        live.finish = { resolve };
      }),
      cancel: vi.fn(),
    };
  };
}

function mockMicrophone() {
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] })) },
  });
  class FakeMediaRecorder {
    static isTypeSupported = () => true;
    state: RecordingState = "inactive";
    mimeType = "audio/webm";
    ondataavailable: ((event: BlobEvent) => void) | null = null;
    onstop: (() => void) | null = null;
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      this.ondataavailable?.({ data: new Blob(["voice"]) } as BlobEvent);
      this.onstop?.();
    }
  }
  class FakeAudioContext {
    state: AudioContextState = "running";
    createMediaStreamSource() {
      return { connect: vi.fn(), disconnect: vi.fn() };
    }
    createAnalyser() {
      return {
        fftSize: 256,
        smoothingTimeConstant: 0,
        disconnect: vi.fn(),
        getByteTimeDomainData: (data: Uint8Array) => data.fill(128),
      };
    }
    close = vi.fn(async () => undefined);
    resume = vi.fn(async () => undefined);
  }
  vi.stubGlobal("MediaRecorder", FakeMediaRecorder);
  vi.stubGlobal("AudioContext", FakeAudioContext);
  vi.spyOn(window, "requestAnimationFrame").mockImplementation(() => 1);
  vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => undefined);
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  live.onPartial = null;
  live.finish = null;
});

describe("ThreadComposer live dictation", () => {
  it("shows recognised words greyed inside the input, then leaves the final text editable", async () => {
    installLiveClient();
    mockMicrophone();
    const onSend = vi.fn();
    const onTranscribeAudio = vi.fn(async () => "uploaded clip");
    render(
      <ThreadComposer
        onSend={onSend}
        onTranscribeAudio={onTranscribeAudio}
        transcriptionProvider="local"
      />,
    );
    const input = screen.getByRole("textbox", { name: "Message input" });
    fireEvent.change(input, { target: { value: "Draft" } });

    fireEvent.click(screen.getByRole("button", { name: "Voice input" }));
    await waitFor(() => expect(live.onPartial).not.toBeNull());
    act(() => live.onPartial!("hello wrold"));

    // The words appear in the input itself, after the draft, drawn greyed.
    expect(input).toHaveValue("Draft hello wrold");
    expect(input).toHaveAttribute("readonly");
    expect(screen.getByTestId("composer-live-transcript")).toHaveTextContent("hello wrold");
    expect(screen.getByTestId("composer-live-transcript")).toHaveClass("text-muted-foreground");

    // Enter does not send half-recognised text.
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSend).not.toHaveBeenCalled();

    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 700));
    });
    fireEvent.click(screen.getByRole("button", { name: "Stop recording" }));
    await waitFor(() => expect(live.finish).not.toBeNull());
    // Still greyed while the final pass and correction run.
    expect(input).toHaveValue("Draft hello wrold");
    expect(screen.getByTestId("composer-live-transcript")).toBeInTheDocument();

    await act(async () => live.finish!.resolve("Hello world."));

    await waitFor(() => expect(input).toHaveValue("Draft Hello world."));
    expect(input).not.toHaveAttribute("readonly");
    expect(screen.queryByTestId("composer-live-transcript")).not.toBeInTheDocument();
    expect(onTranscribeAudio).not.toHaveBeenCalled();

    fireEvent.change(input, { target: { value: "Draft Hello world, edited." } });
    expect(input).toHaveValue("Draft Hello world, edited.");
    expect(onSend).not.toHaveBeenCalled();
  });
});
