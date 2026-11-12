# Watch the sim live (Isaac Sim UI over WebRTC)

This gets the Go2 walking in the Isaac Sim UI on your laptop while the sim runs on a remote GPU machine. Below,
`<host>` is the machine's ssh name, `<host-ip>` its IP address, and `$WORK` the repo path on it.

You need a direct network path to the machine for UDP 47998 (the video stream), because `ssh -L` can't tunnel UDP.
On a university or company network that usually means being on site or on its VPN.

## 0. One-time: install the client

Download NVIDIA's Isaac Sim WebRTC Streaming Client (2.0.0) for your OS from the Isaac Sim docs. On macOS:

- Apple Silicon: https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-macos-aarch64.dmg
- Intel: https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-macos-x86_64.dmg

If macOS blocks it, right-click the app and choose Open.

## 1. Push the code to the GPU machine

```bash
REMOTE=<host> REMOTE_WORK=$WORK scripts/sync_to_remote.sh
```

## 2. On the GPU machine: start the sim with streaming on

```bash
ssh <host>
cd $WORK
scripts/run_sim.sh ground --stream --public-ip <host-ip>
tail -f logs/sim.log
```

Wait for `Isaac Sim Full Streaming App is loaded.` in the log (Ctrl+C stops the `tail`, not the sim).
The first start compiles shaders and can take a few minutes.

## 3. On your laptop: connect

Open the streaming client, set the server to `<host-ip>` and click Connect.
The Go2 should appear on a grey floor in the viewport.

## 4. On the GPU machine (second terminal): make the Go2 navigate

Without this the robot just stands there.

```bash
cd $WORK
scripts/run_vlm.sh
scripts/run_stack.sh enable:=true
```

## 5. Stop everything

Close the client first (closing it also quits the sim), then:

```bash
cd $WORK
scripts/shutdown.sh
```

`shutdown.sh` only stops this project's `sngo2-*` tmux sessions. Don't leave the stream running: it has no
authentication or encryption.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Client can't connect | No direct route to the host, or the sim hasn't finished loading (check `logs/sim.log`). |
| Connects, black screen | UDP 47998 is blocked between you and the host. Fall back to the recorded MP4s in `demos/runs/<run>/`. |
| `port already in use` | Another streaming app is up. Check with `ss -lntu \| grep -E '49100\|47998'`; only stop processes that are yours (`scripts/shutdown.sh`). |
| `sngo2-sim already exists` | `scripts/shutdown.sh` first. |
| Sim runs slowly | Headless runs reach ~1.0× real time (capped there by `--max-rtf`). `--stream` renders the UI at 30 Hz sim time (`--render-hz` to change) plus encoding, so expect it to be slower. |

`scripts/run_demo.sh` (the one-command recorded demo) doesn't pass `--stream`; it stays headless.
