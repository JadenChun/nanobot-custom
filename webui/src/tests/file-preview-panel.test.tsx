import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { FilePreviewPanel } from "@/components/FilePreviewPanel";
import { setAppLanguage } from "@/i18n";
import { fetchFilePreview } from "@/lib/api";
import type { SessionArtifact } from "@/lib/types";

vi.mock("@/components/CodeBlock", () => ({
  CodeBlock: ({
    code,
    language,
    highlight,
  }: {
    code: string;
    language?: string;
    highlight?: boolean;
  }) => (
    <pre
      data-testid="mock-code-block"
      data-language={language}
      data-highlight={String(highlight)}
    >
      {code}
    </pre>
  ),
}));

vi.mock("@/components/PdfPreview", () => ({
  default: ({ src, fileName }: { src: string; fileName: string }) => (
    <div data-testid="mock-pdf-preview" data-src={src} data-filename={fileName} />
  ),
}));

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    fetchFilePreview: vi.fn(),
  };
});

describe("FilePreviewPanel", () => {
  beforeEach(async () => {
    await setAppLanguage("en");
    vi.mocked(fetchFilePreview).mockReset();
  });

  it("shows a compact breadcrumb with one file name and a visible close action", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    vi.mocked(fetchFilePreview).mockResolvedValue({
      path: "/Users/hr/workspace/quicksort.py",
      display_path: "quicksort.py",
      language: "python",
      content: "print('ok')",
      truncated: false,
    });

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="quicksort.py"
        token="tok"
        onClose={onClose}
      />,
    );

    const codeBlock = await screen.findByTestId("mock-code-block");
    expect(codeBlock).toHaveTextContent("print('ok')");
    expect(codeBlock).toHaveAttribute("data-language", "python");
    expect(codeBlock).toHaveAttribute("data-highlight", "true");
    expect(screen.getByTestId("file-preview-breadcrumb")).toHaveTextContent("...");
    expect(screen.getByTestId("file-preview-breadcrumb")).toHaveTextContent("workspace");
    expect(screen.getByTestId("file-preview-title")).toHaveTextContent("quicksort.py");
    expect(screen.getAllByText("quicksort.py")).toHaveLength(1);

    const closeButton = screen.getByRole("button", { name: "Close file preview" });
    expect(closeButton).toBeVisible();

    await user.click(closeButton);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("updates translated chrome without refetching the open file", async () => {
    vi.mocked(fetchFilePreview).mockResolvedValue({
      path: "/workspace/notes.txt",
      display_path: "notes.txt",
      language: "text",
      content: "plain notes",
      truncated: false,
    });

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="notes.txt"
        token="tok"
        onClose={() => {}}
      />,
    );

    await screen.findByTestId("mock-code-block");
    expect(fetchFilePreview).toHaveBeenCalledTimes(1);

    await act(async () => {
      await setAppLanguage("zh-CN");
    });

    expect(fetchFilePreview).toHaveBeenCalledTimes(1);
  });

  it("refetches only when the refresh key changes for the same preview", async () => {
    vi.mocked(fetchFilePreview)
      .mockResolvedValueOnce({
        path: "/workspace/notes.txt",
        display_path: "notes.txt",
        language: "text",
        content: "notes v1",
        truncated: false,
      })
      .mockResolvedValueOnce({
        path: "/workspace/notes.txt",
        display_path: "notes.txt",
        language: "text",
        content: "notes v2",
        truncated: false,
      });

    const { rerender } = render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="notes.txt"
        token="tok"
        refreshKey={0}
        onClose={() => {}}
      />,
    );

    const codeBlock = await screen.findByTestId("mock-code-block");
    expect(codeBlock).toHaveTextContent("notes v1");
    expect(fetchFilePreview).toHaveBeenCalledTimes(1);

    rerender(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="notes.txt"
        token="tok"
        refreshKey={1}
        onClose={() => {}}
      />,
    );

    await screen.findByText("notes v2");
    expect(screen.getByTestId("mock-code-block")).toHaveTextContent("notes v2");
    expect(fetchFilePreview).toHaveBeenCalledTimes(2);

    rerender(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="notes.txt"
        token="tok"
        refreshKey={1}
        onClose={() => {}}
      />,
    );

    expect(fetchFilePreview).toHaveBeenCalledTimes(2);
    expect(screen.queryByTestId("file-preview-download")).not.toBeInTheDocument();
  });

  it("renders image preview with header download link", async () => {
    vi.mocked(fetchFilePreview).mockResolvedValue({
      kind: "image",
      path: "/workspace/chart.png",
      display_path: "chart.png",
      project_path: "/workspace",
      language: "",
      content: "",
      size: 2048,
      truncated: false,
      mime: "image/png",
      media_url: "/api/media/sig/chart",
    });

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="chart.png"
        token="tok"
        onClose={() => {}}
      />,
    );

    const img = await screen.findByRole("img", { name: "chart.png" });
    expect(img).toHaveAttribute("src", "/api/media/sig/chart");
    expect(screen.getByTestId("image-viewer-toolbar")).toBeInTheDocument();
    const download = screen.getByTestId("file-preview-download");
    expect(download).toHaveAttribute("href", "/api/media/sig/chart");
    expect(download).toHaveAttribute("download", "chart.png");
  });

  it("renders standard video preview", async () => {
    vi.mocked(fetchFilePreview).mockResolvedValue({
      kind: "video",
      path: "/workspace/demo.mp4",
      display_path: "demo.mp4",
      project_path: "/workspace",
      language: "",
      content: "",
      size: 4096,
      truncated: false,
      mime: "video/mp4",
      media_url: "/api/media/sig/demo",
    });

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="demo.mp4"
        token="tok"
        onClose={() => {}}
      />,
    );

    const container = await screen.findByTestId("file-preview-video");
    const video = container.querySelector("video");
    expect(video).not.toBeNull();
    expect(video).toHaveAttribute("src", "/api/media/sig/demo");
    expect(video).toHaveAttribute("controls");
    expect(screen.getByTestId("file-preview-download")).toHaveAttribute("href", "/api/media/sig/demo");
  });

  it("replaces a video that cannot play with retry and download actions", async () => {
    vi.mocked(fetchFilePreview).mockResolvedValue({
      kind: "video",
      path: "/workspace/clip.avi",
      display_path: "clip.avi",
      project_path: "/workspace",
      language: "",
      content: "",
      size: 4096,
      truncated: false,
      mime: "video/x-msvideo",
      media_url: "/api/media/sig/clip",
    });
    const load = vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => {});

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="clip.avi"
        token="tok"
        onClose={() => {}}
      />,
    );

    const container = await screen.findByTestId("file-preview-video");
    const video = container.querySelector("video")!;
    fireEvent.error(video);

    const fallback = within(container).getByRole("status");
    expect(fallback).toHaveTextContent("This video can't be played here.");
    expect(video).not.toHaveAttribute("controls");
    expect(within(fallback).getByRole("link", { name: "Download video" }))
      .toHaveAttribute("href", "/api/media/sig/clip");

    fireEvent.click(within(fallback).getByRole("button", { name: "Try again" }));
    expect(load).toHaveBeenCalled();
    expect(within(container).queryByRole("status")).toBeNull();
    expect(video).toHaveAttribute("controls");
    load.mockRestore();
  });

  it("renders audio preview card with metadata and controls", async () => {
    vi.mocked(fetchFilePreview).mockResolvedValue({
      kind: "audio",
      path: "/workspace/voice.m4a",
      display_path: "voice.m4a",
      project_path: "/workspace",
      language: "",
      content: "",
      size: 10240,
      truncated: false,
      mime: "audio/mp4",
      media_url: "/api/media/sig/voice",
    });

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="voice.m4a"
        token="tok"
        onClose={() => {}}
      />,
    );

    const container = await screen.findByTestId("file-preview-audio");
    const audio = container.querySelector("audio");
    expect(audio).not.toBeNull();
    expect(audio).toHaveAttribute("src", "/api/media/sig/voice");
    expect(audio).toHaveAttribute("controls");
    expect(container).toHaveTextContent("10 KB");
    expect(container).toHaveTextContent("audio/mp4");
    expect(screen.getByTestId("file-preview-download")).toHaveAttribute("href", "/api/media/sig/voice");
  });

  it("lazy-loads PdfPreview for pdf payloads with header download link", async () => {
    vi.mocked(fetchFilePreview).mockResolvedValue({
      kind: "pdf",
      path: "/home/jaden/Documents/Freelance/Records/T&C/company website/docs/INV-000009.pdf",
      display_path: "INV-000009.pdf",
      project_path: "/home/jaden/Documents/Freelance",
      language: "",
      content: "",
      size: 878937,
      truncated: false,
      mime: "application/pdf",
      media_url: "/api/media/sig/inv9",
    });

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="INV-000009.pdf"
        token="tok"
        onClose={() => {}}
      />,
    );

    const pdf = await screen.findByTestId("mock-pdf-preview");
    expect(pdf).toHaveAttribute("data-src", "/api/media/sig/inv9");
    expect(pdf).toHaveAttribute("data-filename", "INV-000009.pdf");
    const download = screen.getByTestId("file-preview-download");
    expect(download).toHaveAttribute("href", "/api/media/sig/inv9");
    expect(download).toHaveAttribute("download", "INV-000009.pdf");
  });

  it("unmounts PdfPreview when hidden and remounts cleanly when reopened", async () => {
    vi.mocked(fetchFilePreview).mockResolvedValue({
      kind: "pdf",
      path: "/workspace/report.pdf",
      display_path: "report.pdf",
      project_path: "/workspace",
      language: "",
      content: "",
      size: 12345,
      truncated: false,
      mime: "application/pdf",
      media_url: "/api/media/sig/report",
    });

    const { rerender } = render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="report.pdf"
        token="tok"
        modal={false}
        visible={true}
        onClose={() => {}}
      />,
    );

    expect(await screen.findByTestId("mock-pdf-preview")).toBeInTheDocument();

    rerender(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="report.pdf"
        token="tok"
        modal={false}
        visible={false}
        onClose={() => {}}
      />,
    );

    expect(screen.queryByTestId("mock-pdf-preview")).not.toBeInTheDocument();

    rerender(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="report.pdf"
        token="tok"
        modal={false}
        visible={true}
        onClose={() => {}}
      />,
    );

    expect(await screen.findByTestId("mock-pdf-preview")).toBeInTheDocument();
  });

  it("shows Open in folder and Open with actions for local previews and invokes file_preview.open", async () => {
    const user = userEvent.setup();
    const requestMutation = vi.fn().mockResolvedValue({
      ok: true,
      action: "reveal",
      path: "/workspace/INV-000009.pdf",
    });
    vi.mocked(fetchFilePreview).mockResolvedValue({
      kind: "pdf",
      path: "/workspace/INV-000009.pdf",
      display_path: "INV-000009.pdf",
      project_path: "/workspace",
      language: "",
      content: "",
      size: 878937,
      truncated: false,
      mime: "application/pdf",
      media_url: "/api/media/sig/inv9",
      local_actions: true,
      open_with_apps: [
        { id: "org.onlyoffice.desktopeditors.desktop", name: "ONLYOFFICE", default: true },
        { id: "org.gnome.Papers.desktop", name: "Papers", default: false },
      ],
    });

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="INV-000009.pdf"
        token="tok"
        transport={{ requestMutation }}
        onClose={() => {}}
      />,
    );

    const openFolder = await screen.findByTestId("file-preview-open-folder");
    await user.click(openFolder);
    expect(requestMutation).toHaveBeenCalledWith(
      "file_preview.open",
      {
        session_key: "websocket:chat-1",
        path: "/workspace/INV-000009.pdf",
        action: "reveal",
      },
      20_000,
    );

    const openWith = screen.getByTestId("file-preview-open-with");
    await user.click(openWith);
    await user.click(await screen.findByRole("menuitem", { name: "ONLYOFFICE (Default)" }));
    expect(requestMutation).toHaveBeenCalledWith(
      "file_preview.open",
      {
        session_key: "websocket:chat-1",
        path: "/workspace/INV-000009.pdf",
        action: "open",
      },
      20_000,
    );

    await user.click(openWith);
    await user.click(await screen.findByRole("menuitem", { name: "Papers" }));
    expect(requestMutation).toHaveBeenCalledWith(
      "file_preview.open",
      {
        session_key: "websocket:chat-1",
        path: "/workspace/INV-000009.pdf",
        action: "open_with",
        app_id: "org.gnome.Papers.desktop",
      },
      20_000,
    );
  });

  it("hides Open in folder and Open with when local_actions is false", async () => {
    vi.mocked(fetchFilePreview).mockResolvedValue({
      kind: "pdf",
      path: "/workspace/remote.pdf",
      display_path: "remote.pdf",
      project_path: "/workspace",
      language: "",
      content: "",
      size: 1024,
      truncated: false,
      mime: "application/pdf",
      media_url: "/api/media/sig/remote",
      local_actions: false,
    });

    render(
      <FilePreviewPanel
        sessionKey="websocket:chat-1"
        path="remote.pdf"
        token="tok"
        transport={{ requestMutation: vi.fn() }}
        onClose={() => {}}
      />,
    );

    await screen.findByTestId("mock-pdf-preview");
    expect(screen.queryByTestId("file-preview-open-folder")).not.toBeInTheDocument();
    expect(screen.queryByTestId("file-preview-open-with")).not.toBeInTheDocument();
  });

  describe("artifact browsing", () => {
    function artifact(id: string, title: string, mime: string): SessionArtifact {
      const path = `/repo/out/${title}`;
      return {
        id,
        kind: mime.startsWith("text/") ? "document" : "media",
        title,
        path,
        previewPath: path,
        mime,
        url: mime.startsWith("text/") ? null : `/media/${title}`,
        turnId: "t1",
        createdAt: 1,
        updatedAt: 1,
        source: "media_tool",
      };
    }
    const ARTIFACTS = [
      artifact("a1", "teaser.mp4", "video/mp4"),
      artifact("a2", "banner.png", "image/png"),
      artifact("a3", "notes.md", "text/markdown"),
    ];

    beforeEach(() => {
      window.localStorage.removeItem("kohaku.filePreview.artifactList");
      vi.mocked(fetchFilePreview).mockImplementation(async (_token, _key, path) => {
        const match = ARTIFACTS.find((item) => item.previewPath === path);
        if (match?.mime === "video/mp4") {
          return {
            kind: "video",
            path,
            display_path: path,
            project_path: "/repo",
            language: "",
            content: "",
            size: 10,
            truncated: false,
            mime: "video/mp4",
            media_url: "/media/teaser.mp4",
          };
        }
        return {
          path,
          display_path: path,
          project_path: "/repo",
          language: "text",
          content: "notes",
          size: 7,
          truncated: false,
        };
      });
    });

    it("shows the artifact list beside a preview and switches artifacts from it", async () => {
      const user = userEvent.setup();
      const onSelectArtifact = vi.fn();
      render(
        <FilePreviewPanel
          sessionKey="websocket:chat-1"
          path="/repo/out/teaser.mp4"
          token="tok"
          modal={false}
          artifactNavigator={{ artifacts: ARTIFACTS, onSelectArtifact }}
          onClose={vi.fn()}
        />,
      );

      expect(await screen.findByTestId("file-preview-video")).toBeInTheDocument();
      expect(screen.queryByRole("navigation", { name: "Artifacts" })).not.toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "Show artifacts list" }));
      const list = screen.getByRole("navigation", { name: "Artifacts" });
      expect(screen.getByRole("button", { name: "teaser.mp4" })).toHaveAttribute("aria-current", "true");
      expect(window.localStorage.getItem("kohaku.filePreview.artifactList")).toBe("open");

      await user.click(within(list).getByRole("button", { name: "notes.md" }));
      expect(onSelectArtifact).toHaveBeenLastCalledWith(ARTIFACTS[2]);

      // The first artifact has no previous one; the media preview offers the next.
      expect(screen.queryByTestId("file-preview-previous-artifact")).not.toBeInTheDocument();
      await user.click(screen.getByTestId("file-preview-next-artifact"));
      expect(onSelectArtifact).toHaveBeenLastCalledWith(ARTIFACTS[1]);
    });

    it("steps through artifacts with the arrow keys", async () => {
      const onSelectArtifact = vi.fn();
      render(
        <FilePreviewPanel
          sessionKey="websocket:chat-1"
          path="/repo/out/banner.png"
          token="tok"
          modal={false}
          artifactNavigator={{ artifacts: ARTIFACTS, onSelectArtifact }}
          onClose={vi.fn()}
        />,
      );
      const panel = await screen.findByTestId("file-preview-panel");
      await screen.findByTestId("mock-code-block");
      fireEvent.keyDown(panel, { key: "ArrowRight" });
      expect(onSelectArtifact).toHaveBeenLastCalledWith(ARTIFACTS[2]);
      fireEvent.keyDown(panel, { key: "ArrowLeft" });
      expect(onSelectArtifact).toHaveBeenLastCalledWith(ARTIFACTS[0]);
      fireEvent.keyDown(panel, { key: "ArrowLeft", metaKey: true });
      expect(onSelectArtifact).toHaveBeenCalledTimes(2);
    });

    it("offers no artifact list for a file that is not an artifact", async () => {
      render(
        <FilePreviewPanel
          sessionKey="websocket:chat-1"
          path="/repo/README.txt"
          token="tok"
          modal={false}
          artifactNavigator={{ artifacts: ARTIFACTS, onSelectArtifact: vi.fn() }}
          onClose={vi.fn()}
        />,
      );
      await screen.findByTestId("mock-code-block");
      expect(screen.queryByTestId("file-preview-artifact-list-toggle")).not.toBeInTheDocument();
    });
  });
});
