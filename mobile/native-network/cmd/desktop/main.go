// Desktop runs the same tsnet broker as Android over private stdin/stdout pipes.
package main

import (
	"bufio"
	"encoding/json"
	"nanobot/mobile/native-network/internal/broker"
	"os"
	"sync"
	"time"
)

type command struct {
	ID      uint64             `json:"id"`
	Op      string             `json:"op"`
	Request broker.HTTPRequest `json:"request"`
	Target  uint64             `json:"target"`
	Data    []byte             `json:"data"`
	Token   string             `json:"token"`
}

func run(core *broker.Core, cmd command) (any, error) {
	switch cmd.Op {
	case "media_open":
		id, err := core.OpenDesktopMediaStream(cmd.Request.Path, cmd.Request.Headers["Range"], cmd.Token)
		if err != nil {
			return nil, err
		}
		info := core.MediaStreamInfo(id)
		info["id"] = id
		return info, nil
	case "media_read":
		buf := make([]byte, 128<<10)
		n := core.ReadMediaStream(cmd.Target, buf)
		if n < 0 {
			return nil, broker.ErrUnavailable
		}
		return buf[:n], nil
	case "media_close":
		core.CloseMediaStream(cmd.Target)
		return nil, nil
	case "http":
		return core.HTTP(cmd.Request)
	case "cancel":
		return nil, core.Cancel(cmd.Target)
	case "open":
		return core.WSOpen(broker.WSRequest{Operation: "mobile_ws", Path: "/mobile/v1/ws", Headers: map[string]string{"Authorization": "Bearer " + cmd.Token}})
	case "send":
		return nil, core.WSSend(cmd.Target, 0, cmd.Data)
	case "close":
		return nil, core.WSClose(cmd.Target)
	case "ping":
		return true, core.WSPing(cmd.Target)
	case "resume":
		core.NetworkChanged()
		return nil, nil
	}
	return nil, broker.ErrInvalid
}

func main() {
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 65536), 52<<20)
	var cfg broker.Config
	if !in.Scan() || json.Unmarshal(in.Bytes(), &cfg) != nil {
		return
	}
	core, err := broker.NewCore(cfg)
	if err != nil {
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"event": map[string]any{"type": "node_state", "state": "error", "message": err.Error()}})
		return
	}
	if err := core.Start(); err != nil {
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"event": map[string]any{"type": "node_state", "state": "error", "message": err.Error()}})
		return
	}
	defer core.Stop()
	var lock sync.Mutex
	encoder := json.NewEncoder(os.Stdout)
	output := func(record any) {
		lock.Lock()
		defer lock.Unlock()
		if encoder.Encode(record) != nil {
			os.Exit(1)
		}
	}
	go func() {
		buf := make([]byte, 65536)
		for {
			n, err := core.PollEvent(buf)
			if err == broker.ErrBufferSmall {
				buf = make([]byte, core.PendingEventSize())
				continue
			}
			if err != nil {
				return
			}
			if n == 0 {
				time.Sleep(20 * time.Millisecond)
				continue
			}
			output(map[string]any{"event": json.RawMessage(buf[:n])})
		}
	}()
	for in.Scan() {
		var cmd command
		if json.Unmarshal(in.Bytes(), &cmd) != nil {
			return
		}
		dispatch := func(cmd command) {
			value, err := run(core, cmd)
			reply := map[string]any{"id": cmd.ID, "value": value}
			if err != nil {
				reply["error"] = err.Error()
			}
			output(reply)
		}
		if cmd.Op == "open" || cmd.Op == "ping" || cmd.Op == "media_open" || cmd.Op == "media_read" {
			go dispatch(cmd)
		} else {
			dispatch(cmd)
		}
	}
}
