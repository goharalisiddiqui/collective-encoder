# Callbacks (`collective_encoder.callbacks`)

PyTorch Lightning callbacks used during model training in `collective-encoder`.

---

## Available Callbacks

### `EMACallback` (`collective_encoder/callbacks/ema.py`)

Maintains an exponential moving average (EMA) of trainable floating-point model weights.

- **Update cadence**: Updates once per optimizer step (tracking `trainer.global_step`, so gradient accumulation steps are handled correctly) using a ramp-up decay factor $\min(\text{decay}, \frac{1 + n}{10 + n})$.
- **Evaluation swapping**: Automatically swaps EMA shadow weights into the model during validation, testing, and prediction, and restores online weights afterward.
- **Checkpointing**: Writes EMA shadow weights into `checkpoint["state_dict"]` for inference while persisting both `shadow_params` and `online_params` (plus `step` and `last_global_step`) inside `checkpoint["ema_state"]` for clean training resumption.

#### Configuration in Trainer YAML

```yaml
ema: true
ema_args:
  decay: 0.995
  warmup_steps: 100
  update_every: 1
```

#### Options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `decay` | `float` | `0.995` | Target EMA decay factor in `(0, 1)`. |
| `warmup_steps` | `int` | `0` | Initial optimizer steps where shadow weights copy online weights directly before exponential smoothing begins. |
| `update_every` | `int` | `1` | Apply an EMA update once every `update_every` optimizer steps after warmup. |

---

> **Note on KLD Schedulers**: KL divergence capacity schedulers (`KLDLinearScheduler`, `KLDAutoScheduler`, `KLDFixedScheduler`) live under `collective_encoder/losses/kld_schedulers/` and are documented in [`losses/README.md`](../losses/README.md).
