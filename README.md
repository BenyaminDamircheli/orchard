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
uv run orchard start examples/grpo.py -n 2
```

On the joining machine:

```
uv run orchard join
```

## examples

- `examples/grpo.py` — small GRPO loop on a tiny LM, syncing with SparseLoCo. Good smoke test.
- `examples/distributed_train.py` — plain data-parallel training using `average_gradients`.
- `examples/train.py` — LoRA fine-tuning of SmolLM2-135M (run `uv sync --extra examples` first to pull in `mlx-lm`).

## how it works

The collective layer is a ring all-reduce with sub-chunking. The transport layer starts on a peer-to-peer link and probes for a direct TCP path during init; if both peers are on the same Wi-Fi, the data plane upgrades and the P2P link drops to control-plane duty.

There is also a `DiLoCo` / `SparseLoCo` wrapper for inner-outer optimization. Useful when you really are on a slow link, since you can run hundreds of local steps between syncs.

## status

This is more so for learning. I don't really intend to take this anywhere, but it was extremely interesting learning about how distributed training can be done on MacBooks over AirDrop and how this could potentially transfer over to more traditional GPU setups if somebody can create a protocol like this that scales.
