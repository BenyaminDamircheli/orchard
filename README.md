# orchard

Distributed training across Apple devices with AirDrop.

This past term at school I was trying to learn about distributed neural network training. The hardest part early on was the config, which included many things I'd never heard about, like hostfiles, NCCL flags, firewall holes, SSH keys, version drift between machines.

orchard is an exploration into potential zero-config distributed training setups, on Apple devices. Two MacBooks in the same room can find each other via AirDrop and start training without any config files, and without needing to share a Wi-Fi network. If they do share Wi-Fi, the gradient sync transparently upgrades to direct TCP. If not, training still runs over the peer-to-peer link.

## screenshots

![training dashboard](orchard/public/dashboard.png)

![cluster picker](orchard/public/join.png)

## install

```
git clone https://github.com/BenyaminDamircheli/orchard.git
cd orchard
uv sync
```

The first time you use the P2P transport, orchard compiles a small Swift helper. You'll need the Xcode command-line tools (`xcode-select --install`) on each machine.

## quickstart

On the coordinator machine:

```
uv run orchard start orchard/examples/grpo.py -n 2
```

On the joining machine:

```
uv run orchard join
```

`-n` is the total number of Macs, including the coordinator. The coordinator waits until all of them join. Press Ctrl-C to cancel.

Other commands:

- `uv run orchard run <script>` runs a script on this Mac only, with the same dashboard.
- `uv run orchard join <name>` joins a cluster by name, without the picker.
- `uv run orchard status` shows system info and nearby clusters.
- Add `--logs` to `run`, `start`, or `join` to get plain terminal output instead of the dashboard.

Joining runs the coordinator's script on your machine. Only join clusters you trust.

## writing a script

A script defines `main()`. Call `orchard.report(loss)` once per step so the dashboard can show step, loss, and speed.

```python
import orchard

def main():
    world = orchard.init()
    for batch in data[world.rank()::world.size()]:
        loss, grads = loss_and_grad(model, batch)
        grads = orchard.average_gradients(grads)
        optimizer.update(model, grads)
        mx.eval(model.state, optimizer.state)
        orchard.report(loss.item())
```

## examples

- `orchard/examples/grpo.py` — small GRPO loop on a tiny LM, syncing with SparseLoCo. Good smoke test.
- `orchard/examples/distributed_train.py` — plain data-parallel training using `average_gradients`.
- `orchard/examples/train.py` — LoRA fine-tuning of SmolLM2-135M (run `uv sync --extra examples` first to pull in `mlx-lm`).

## the dashboard

`start`, `join`, and `run` open a live dashboard:

- **header**: the cluster name and ID, your role and rank, the data plane (wifi or awdl), and the run state (starting, training, complete, or failed) with elapsed time.
- **cards**: your current step, loss with its trend, mean and slowest sync time, and steps per second.
- **loss chart**: the cluster's mean loss over time. Low values are green and high values are red.
- **nodes**: one row per Mac with its step, loss, and sync time. The panel border shows the ring order. Dead nodes show a red dot.
- **output**: everything your script prints, plus orchard's own warnings. Errors show in red with the full traceback.

Keys:

| key | action |
|---|---|
| `q` | quit. While training runs, press `q` twice to stop it. |
| `o` | expand the output panel to full screen, or restore it |
| `esc` | restore the output panel |

The `join` picker lists nearby clusters with the script each one runs, how many Macs it needs, and how long ago it appeared. A detail panel shows the selected cluster. Use the arrow keys to select and Enter to join.

If something goes wrong, the Swift helper's log stays in `~/.orchard/logs/`. Logs from clean runs are deleted.

## how it works

The collective layer is a ring all-reduce with sub-chunking. The transport layer starts on a peer-to-peer link and probes for a direct TCP path during init; if both peers are on the same Wi-Fi, the data plane upgrades and the P2P link drops to control-plane duty.

There is also a `DiLoCo` / `SparseLoCo` wrapper for inner-outer optimization. Useful when you really are on a slow link, since you can run hundreds of local steps between syncs.

## fixes in this version

These bugs stopped multi-machine training or gave wrong results:

- **Ring all-reduce crashed on start.** `RingAllReduce` called `_setup_ring`, but the method was named `setup_ring`. Every run with 2 or more nodes raised `AttributeError`.
- **`all_gather` returned nothing.** The function body was cut off, so SparseLoCo, DeMo, quantized DiLoCo, and `orchard.all_gather` all failed. The GRPO quickstart uses SparseLoCo, so it could not run on 2 Macs.
- **Gradients inside lists were not averaged.** The gradient packer only walked dicts. Models that keep layers in a list (most transformers, and `distributed_train.py`) sent zero values, and each Mac trained alone without an error. The packer now uses `mlx.utils.tree_flatten`.
- **Ring order was wrong after a node dropped.** After a reform, the ring used the global rank instead of the position in the live ring. For example, ranks 0 and 2 in a 2-node ring both took slot 0, and the sums were wrong.
- **The Swift helper could freeze training.** Its stderr went to a pipe that nothing read, and it logged every received frame. When the 64 KB pipe filled, the helper blocked. The helper now writes to a log file, and the per-frame log line is gone.
- **Messages could interleave on the helper socket.** Each peer connection had its own send lock, but all peers share one socket. With 3 or more Macs, two threads could write at the same time and corrupt the stream. All connections now share one lock.
- **The coordinator gave up after 30 seconds.** If the other Macs took longer to join, `orchard start` failed with "Swift helper died before ready". The CLI now waits until all Macs join or you press Ctrl-C. The helper process also stops when you cancel, so it no longer keeps advertising a dead cluster.
- **Healthy nodes were removed as "stragglers".** With 3 or more nodes, a node more than 2 steps behind the median was removed. Step counts arrive every 2 seconds, so fast training removed healthy nodes. Synchronous all-reduce keeps nodes in step anyway, so this check is gone. Nodes are still removed on disconnect or a missed heartbeat.
- **TCP-mode joiners never got the script.** `orchard join` with `ORCHARD_TRANSPORT=tcp` stopped with "script not received". The joiner now requests the script from the coordinator.
- **The dashboard log was always empty.** Textual replaces `sys.stdout` while the app runs, so the old capture never received output. The dashboard now uses Textual's print capture. Orchard's log lines go to the output panel too, instead of drawing over the screen.
- **Stats were wrong.** Each `average_gradients` call reset the reported loss to 0. DiLoCo and SparseLoCo never advanced the step counter. The coordinator always showed its own host as `node-0`. `orchard.report(loss)` now advances the step, and every sync path records sync time.
- **Clusters never left the picker.** The AWDL browser ignored "lost" events, and the Bonjour browser could not match removed services. Both now remove clusters that go away.
- **The README paths were wrong.** The examples live in `orchard/examples/`, not `examples/`.

The UI is new: a shared color theme, the dashboard and picker above, a spinner while Macs connect, and a clean exit on Ctrl-C.

## tests

```
uv sync --extra dev
uv run pytest
```

The tests cover ring all-reduce and all-gather (including a reformed ring with gaps in the ranks), gradient packing for nested lists, stats, the control protocol, and both terminal apps in headless mode.

## status

This is more so for learning. I don't really intend to take this anywhere, but it was extremely interesting learning about how distributed training can be done on MacBooks over AirDrop and how this could potentially transfer over to more traditional GPU setups if somebody can create a protocol like this that scales.
