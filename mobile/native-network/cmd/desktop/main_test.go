package main

import (
	"errors"
	"nanobot/mobile/native-network/internal/broker"
	"testing"
)

func TestRunCommandDispatch(t *testing.T) {
	core, err := broker.NewTestCore(broker.Config{
		Origin:         "https://gateway.example.ts.net",
		InstallationID: "test-installation",
		Hostname:       "kohaku-desktop-test",
		StateDir:       t.TempDir(),
		StateKeyBase64: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
	}, nil)
	if err != nil {
		t.Fatalf("NewTestCore failed: %v", err)
	}

	if _, err := run(core, command{ID: 1, Op: "unknown"}); !errors.Is(err, broker.ErrInvalid) {
		t.Fatalf("expected ErrInvalid for unknown op, got %v", err)
	}

	val, err := run(core, command{ID: 2, Op: "resume"})
	if err != nil || val != nil {
		t.Fatalf("expected (nil, nil) for resume, got (%v, %v)", val, err)
	}

	if _, err := run(core, command{ID: 3, Op: "close", Target: 999}); !errors.Is(err, broker.ErrNotFound) {
		t.Fatalf("expected ErrNotFound for closing missing ws, got %v", err)
	}

	if _, err := run(core, command{ID: 4, Op: "cancel", Target: 999}); !errors.Is(err, broker.ErrNotFound) {
		t.Fatalf("expected ErrNotFound for cancelling missing request, got %v", err)
	}
}
