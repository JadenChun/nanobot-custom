// Deterministic AppKit fixture for the live computer_use acceptance test.
//
// Two windows ("Kohaku Fixture A" / "Kohaku Fixture B"), each with an editable text
// field, an "Increment" button and a "Count N: k" label. No state restoration, never
// activates itself: the test launches it with `open -g` so it stays in the background.
import AppKit

final class Pane: NSObject {
    let window: NSWindow
    let field = NSTextField(string: "")
    let label = NSTextField(labelWithString: "")
    var count = 0
    let name: String

    init(name: String, origin: NSPoint) {
        self.name = name
        window = NSWindow(
            contentRect: NSRect(x: origin.x, y: origin.y, width: 360, height: 160),
            styleMask: [.titled, .closable], backing: .buffered, defer: false)
        super.init()
        window.title = "Kohaku Fixture \(name)"
        window.isRestorable = false
        window.isReleasedWhenClosed = false

        field.frame = NSRect(x: 20, y: 110, width: 320, height: 24)
        field.setAccessibilityLabel("Input \(name)")
        field.setAccessibilityIdentifier("input-\(name)")

        let button = NSButton(title: "Increment \(name)", target: self, action: #selector(increment))
        button.frame = NSRect(x: 20, y: 64, width: 160, height: 32)
        button.setAccessibilityIdentifier("increment-\(name)")

        label.frame = NSRect(x: 20, y: 24, width: 320, height: 24)
        label.setAccessibilityIdentifier("count-\(name)")
        refresh()

        for view in [field, button, label] { window.contentView?.addSubview(view) }
        window.orderFront(nil)  // visible, but the app is never activated
    }

    @objc func increment() {
        count += 1
        refresh()
    }

    func refresh() {
        label.stringValue = "Count \(name): \(count)"
        label.setAccessibilityLabel("Count \(name): \(count)")
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    var panes: [Pane] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        panes = [Pane(name: "A", origin: NSPoint(x: 120, y: 420)),
                 Pane(name: "B", origin: NSPoint(x: 520, y: 420))]
    }

    func applicationSupportsSecureRestorableState(_ app: NSApplication) -> Bool { true }
    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }
}

UserDefaults.standard.register(defaults: ["NSQuitAlwaysKeepsWindows": false])
let app = NSApplication.shared
let delegate = Delegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
