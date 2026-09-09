# NeuralRNN API Reference

> **Version**: 0.4.0
>
> This document is the complete API reference for the NeuralRNN framework. It covers every public module, class, and function.

---

## 1. Top-Level Exports

All commonly used symbols are re-exported from `neuralrnn` for convenience:

```python
from neuralrnn import (
    # Core
    NeuralRNNConfig, NeuralDynamicsModel, DynamicsModelOutput,
    # Auto factories
    AutoConfig, AutoModel, register_config, register_model,
    # Data
    BaseDataset, StandardScaler, CustomDataset,
    CognitiveTaskDataset, ReconstructionDataset, ContingencyDataset,
    DATASET_REGISTRY, DatasetSpec, load_dataset,
    # Training
    Trainer, TrainingArguments,
    Objective, SupervisedObjective, RegularizedSupervisedObjective,
    TeacherForcingObjective, BehavioralObjective, VariationalObjective,
    ReconstructionObjective, ConstrainedSupervisedObjective, TDObjective,
    build_objective, register_objective, OBJECTIVE_REGISTRY, AutoObjective,
    masked_mse, masked_cross_entropy, masked_nll, loss_mse,
    activity_l2, weight_l2, weight_l1,
    orthogonality_penalty, model_orthogonality_penalty,
    accuracy_classification, accuracy_general,
    # RL
    ActorCriticConfig, ActorCriticModel,
    make_env, register_env, ENV_REGISTRY, SyncVectorEnv,
    RLTrainer, RLTrainingArguments,
    PPOLoss, ReinforceLoss, build_rl_loss, register_rl_loss, RL_LOSS_REGISTRY,
    NStepReturns, GAE, build_return_estimator,
    RecurrentRolloutBuffer, collect_episodes,
)
```

---

## 2. Configuration System

### `NeuralRNNConfig`

**Module**: `neuralrnn.configuration_utils`

Base configuration class for all models (analogous to HuggingFace `PretrainedConfig`). Every model family subclasses this and adds its own fields.

```python
class NeuralRNNConfig:
    model_type: str = ""            # Unique registry key, e.g. "shallow_plrnn"

    def __init__(
        self,
        input_dim: int = 0,         # External input dimension K (0 = no input)
        latent_dim: int = 0,        # Latent state dimension M
        output_dim: int = 0,        # Readout dimension
        dt: float | None = None,    # Euler step for continuous-time models
        activation: str = "relu",   # Nonlinearity name (see neuralrnn.activations.SUPPORTED_ACTIVATIONS)
        freeze_input: bool = False,      # Freeze input-layer parameters
        freeze_recurrent: bool = False,  # Freeze recurrent / hidden parameters
        freeze_output: bool = False,     # Freeze output / readout parameters
        freeze_h0: bool = False,         # Freeze initial-state parameters
        **kwargs: Any,              # Forward-compat: unknown keys stored as attrs
    ) -> None: ...
```

**Note**: The four `freeze_*` flags provide a convenient way to implement reservoir-computing training. They are automatically serialized with the config and respected by all built-in models. The four `freeze_*` flags plus `model.freeze_parameters(groups=...)` (per-model `_freeze_groups` map `input`/`recurrent`/`output`/`h0`). 

**Methods**:

| Method | Description |
|--------|-------------|
| `to_dict() -> dict` | Serialize all fields to a plain dict |
| `to_json_string() -> str` | JSON string with indentation |
| `to_json_file(save_directory: str) -> str` | Write `config.json` into `save_directory`; returns the path |
| `from_dict(d: dict) -> NeuralRNNConfig` | Class method: reconstruct from dict |
| `from_json_file(json_file: str) -> NeuralRNNConfig` | Class method: read from a `.json` file |
| `from_pretrained(path: str) -> NeuralRNNConfig` | Class method: read from a directory containing `config.json` |

**Usage**:

```python
from neuralrnn import NeuralRNNConfig

# Direct instantiation (rare — prefer AutoConfig)
cfg = NeuralRNNConfig(input_dim=3, latent_dim=64, output_dim=3, dt=100.0)

# Save / load
cfg.to_json_file("my_config/")
cfg2 = NeuralRNNConfig.from_pretrained("my_config/")
```

### Euler Discretization: `alpha` / `dt` / `tau`

All continuous-time model configs expose the same three knobs for the Euler update

`z_t = (1 - alpha) * z_{t-1} + alpha * f(pre)`, 

with `alpha` defined using a single deterministic priority:

1. **`alpha` given explicitly** → used directly (highest priority). If `dt` is also given and
   `alpha != dt/tau`, a `UserWarning` is emitted and `alpha` wins.
2. **`alpha=None`, `dt` `tau` given** → `alpha = dt / tau`.
3. **both None** → family default: `dt = default_dt` and `alpha = default_dt / tau`
   (with `default_dt=None` the model is fully discrete, `alpha = 1.0`).

Validation: `tau <= 0` and `alpha <= 0` raise `ValueError`; `alpha > 1` warns (Euler may be unstable). The resolved `alpha` and effective `dt` are stored on the config and serialized to `config.json`;

**models always read `config.alpha`** and never recompute it. Family defaults:

| Family | `default_dt` | `tau` | resolved default `alpha` |
|---|---|---|---|
| `ctrnn` / `ei_rnn` / `constrained_rnn` (and `se_rnn`, `sparse_rnn`, `modular_rnn`, `multiarea_rnn`) | 100.0 | 100.0 | 1.0 |
| `gain_rnn` | 100.0 | 100.0 | 1.0 |
| `stp_rnn` | 10.0 | 100.0 | 0.1 |
| `latent_circuit` | 40.0 | 200.0 | 0.2 |
| `lowrank_rnn` | 20.0 | 100.0 | 0.2 |

Discrete-map models (`shallow_plrnn`, `dend_plrnn`, `alrnn`) and gated models
(`gated_rnn`, `tiny_rnn`) have no Euler step and do not expose `alpha`.

### Activation Functions: `activation`

All built-in models select their nonlinearities through `neuralrnn.activations.get_activation(name, **kwargs)`:

```python
from neuralrnn.activations import get_activation, SUPPORTED_ACTIVATIONS

fn = get_activation("leaky_relu", negative_slope=0.1)
print(SUPPORTED_ACTIVATIONS)
```

Supported names: `relu`, `tanh`, `sigmoid`, `softplus` (with `beta`), `leaky_relu`/`leakyrelu` (with `negative_slope`), `elu` (with `alpha`), `selu`, `gelu`, `silu`/`swish`, `piecewise_tanh` (with `r0`, `rmax`).

### Nonlinearity mode: `nonlinearity_mode`

CTRNN-lineage configs select **where the nonlinearity `f` sits in the Euler step** via the
unified `nonlinearity_mode` field (`neuralrnn.SUPPORTED_NONLINEARITY_MODES`). With
`pre = W@state + B@x + b` (recurrent noise added on `pre`):

| Mode | Update rule | Meaning |
|---|---|---|
| `"pre_activation"` | `z' = (1-α)z + α·f(pre)` | standard Euler: state relaxes toward `f(pre)` |
| `"post_blend"` | `z' = f((1-α)z + α·pre)` | leak blended **inside** `f` |
| `"rate"` | `r = f(z)`; `z' = (1-α)z + α·(W@r + B@x + b)` | state is a current, `f` maps it to the rate that drives the recurrence |

Model family defaults:

| Family | default `nonlinearity_mode` |
|---|---|
| `ctrnn` / `ei_rnn` / `constrained_rnn` / `se_rnn` / `sparse_rnn` / `modular_rnn` / `multiarea_rnn` / `latent_circuit` | `"pre_activation"` |
| `gain_rnn` | `"rate"` |
| `stp_rnn` | `"post_blend"` |
| `lowrank_rnn` | `"rate"` |

Key distinctions to be aware of:

- **`post_blend` vs `rate`** share the same skeleton (one `f` per step, `W` always reads the rate) and differ only in the **leak**: decay acts on the rate (`post_blend`) or on the current (`rate`). They coincide exactly at `alpha = 1`; with `relu` they differ in subthreshold memory — `rate` keeps negative currents (units can sit below threshold and take time to re-activate), `post_blend` rectifies them away every step.
- **Noise rectification**: in `pre_activation` and `post_blend` the noise on `pre` passes through `f` (rectified for relu); in `rate` mode noise enters the blend unrectified.
- **`rate` mode details (CTRNN family)**: `h2h.bias` stays in `pre` (not inside `f`), and the readout still reads the state `z` (not `f(z)`). `lowrank_rnn` keeps its own family traits in all modes: bias `b` inside `f` in `"rate"` mode (`r = f(z + b)`, moving into the drive in the other modes), noise added **after** the Euler update, and `output_activation` on readout. `latent_circuit` always scales noise as `sqrt(2α)·σ` on `pre`.
- **Fixed points / Jacobians differ across modes** (e.g. `pre_activation` FP: `z = f(Wz+Bx+b)`; `rate` FP: `z = W·f(z)+Bx+b`). All analysis modules go through `recurrence`, so they automatically reflect the configured mode.

---

## 3. Model Base Classes

### `NeuralDynamicsModel`

**Module**: `neuralrnn.modeling_utils`

The universal base class for all RNNs. Analogous to HuggingFace `PreTrainedModel`.

**Core abstraction** (the "hard contract"): every subclass must implement two methods that define the discrete dynamical system `z_t = F(z_{t-1}, x_t), y_t = G(z_t)`:

```python
class NeuralDynamicsModel(nn.Module):
    config_class: type[NeuralRNNConfig] = NeuralRNNConfig

    def __init__(self, config: NeuralRNNConfig) -> None: ...

    # ======== Hard contract (must override) ========
    def recurrence(self, x_t: Tensor | None, z_prev: Tensor,
                   *, inputs: Tensor | None = None) -> Tensor:
        """One-step transition F_θ.
        Args:
            x_t:    (B, input_dim) current input, or None for autonomous systems
            z_prev: (B, M) previous latent state
            inputs: full input sequence (unused by most models; for models that need context)
        Returns:
            z_t: (B, M) next latent state
        """
        raise NotImplementedError

    def readout(self, z_t: Tensor) -> Tensor:
        """Readout G_φ: latent state -> observation/output.
        Args:
            z_t: (B, M)
        Returns:
            y_t: (B, output_dim). For DSR with identity observation, return z_t itself.
        """
        raise NotImplementedError

    # ======== Default implementations (override as needed) ========
    def init_state(self, batch_size: int, device: torch.device | str = "cpu") -> Tensor:
        """Initial latent state z_0. Default: zeros. Override for trainable/encoder init."""

    def forward(self, inputs: Tensor | None = None, *,
                initial_state: Tensor | None = None,
                n_steps: int | None = None,
                return_states: bool = True) -> DynamicsModelOutput:
        """Full rollout: loops recurrence + readout over T steps.
        Args:
            inputs: (B, T, input_dim) or None for autonomous rollout
            initial_state: (B, M) or None (uses init_state)
            n_steps: required when inputs is None
            return_states: whether to store latent trajectories
        Returns:
            DynamicsModelOutput
        """

    @torch.no_grad()
    def generate(self, initial_state: Tensor, n_steps: int,
                 inputs: Tensor | None = None) -> Tensor:
        """Free rollout (no teacher forcing). Returns (B, T+1, M) latent trajectory.
        Used for evaluation and analysis."""

    # ======== Analysis support (analytic models override) ========
    @property
    def supports_analytic_fixed_points(self) -> bool:
        """True if the model provides analytic fixed-point solving."""

    def jacobian(self, z: Tensor, *, inputs: Tensor | None = None) -> Tensor:
        """∂F/∂z at state z. Default: autodiff fallback. Analytic models should override.
        Args:
            z: (M,) single state
        Returns:
            J: (M, M) Jacobian matrix
        """

    def analytic_parameters(self, task_input: Tensor | None = None) -> dict[str, Tensor]:
        """Expose parameters needed by the analytic fixed-point solver (scy_fi).
        Only required when supports_analytic_fixed_points is True.
        Optional task_input allows folding constant external inputs into the effective bias."""

    # ======== Parameter freezing (ESN / reservoir computing) ========
    def freeze_parameters(
        self,
        groups: str | list[str] | None = None,
        patterns: list[str] | None = None,
    ) -> list[str]:
        """Freeze parameters by generic group name(s) and/or regex patterns.
        Common groups: 'input', 'recurrent', 'output', 'h0'."""

    def unfreeze_parameters(
        self,
        groups: str | list[str] | None = None,
        patterns: list[str] | None = None,
    ) -> list[str]:
        """Unfreeze parameters previously frozen via freeze_parameters."""

    def apply_freeze_config(self) -> list[str]:
        """Apply freeze flags stored in self.config. Called automatically
        by built-in models at the end of __init__."""

    # ======== Persistence ========
    def save_pretrained(self, save_directory: str, metadata: dict | None = None) -> None:
        """Write config.json + model.safetensors (+ metadata.json)."""

    @classmethod
    def from_pretrained(cls, path: str, *, map_location: str = "cpu") -> "NeuralDynamicsModel":
        """Restore from a directory. For cross-family loading, use AutoModel.from_pretrained."""

    def num_parameters(self) -> int:
        """Total parameter count."""
```

### `DynamicsModelOutput`

**Module**: `neuralrnn.modeling_utils`

Unified output container returned by `forward()` and `generate()`.

```python
@dataclass
class DynamicsModelOutput:
    outputs: Tensor | None = None    # Readout y_{1:T}, shape (B, T, output_dim)
    states:  Tensor | None = None    # Latent trajectory z_{1:T}, shape (B, T, latent_dim)
    loss:    Tensor | None = None    # Loss computed inside forward (if any)
    extras:  dict[str, Any] | None = None  # Model-specific outputs
```

Supports both attribute access (`out.states`) and dict-style access (`out["states"]`).

### Tensor Shape Convention

| Tensor | Shape | Notes |
|--------|-------|-------|
| Input `inputs` | `(B, T, input_dim)` | batch-first; `None` if no input |
| Latent `states` | `(B, T, latent_dim)` | `latent_dim == M` |
| Output `outputs` | `(B, T, output_dim)` | classification: `output_dim = n_classes` |
| Single step `z_t` | `(B, latent_dim)` | recurrence input/output |

> Note: some reference code often use time-first. If use NeuralRNN must permute to batch-first shape.

---

## 4. Auto Factory

### `AutoConfig`

**Module**: `neuralrnn.auto.configuration_auto`

```python
class AutoConfig:
    @staticmethod
    def for_model(model_type: str, **kwargs) -> NeuralRNNConfig:
        """Create a config by model_type with optional overrides.
        Example: AutoConfig.for_model("shallow_plrnn", latent_dim=3, hidden_dim=50)
        """

    @staticmethod
    def from_pretrained(path: str) -> NeuralRNNConfig:
        """Load config.json from a directory, dispatching to the correct subclass by model_type."""
```

### `AutoModel`

**Module**: `neuralrnn.auto.modeling_auto`

```python
class AutoModel:
    @staticmethod
    def from_config(config) -> NeuralDynamicsModel:
        """Instantiate a model from a config object."""

    @staticmethod
    def from_pretrained(path: str, *, map_location: str = "cpu") -> NeuralDynamicsModel:
        """Load config.json + model.safetensors from a directory."""
```

### Registration Decorators

```python
from neuralrnn import register_model, register_config

# In your modeling file:
@register_model("my_family")
class MyModel(NeuralDynamicsModel):
    config_class = MyConfig
    ...

# Config is auto-registered when the model is registered.
# Manual config registration (rare):
@register_config("my_family")
class MyConfig(NeuralRNNConfig):
    model_type = "my_family"
    ...
```

### Registries

```python
from neuralrnn import MODEL_REGISTRY, CONFIG_REGISTRY

# MODEL_REGISTRY: dict[str, type[NeuralDynamicsModel]]
# CONFIG_REGISTRY: dict[str, type[NeuralRNNConfig]]
```

Lazy loading: model modules are imported on first access via `_LAZY_MODULES` mapping in `auto/modeling_auto.py`. New models need one line added there.

---

## 5. Built-In Models

### CTRNN Family

**Module**: `neuralrnn.models.ctrnn`

Continuous-time RNN with Euler discretization.

#### `CTRNNConfig`

```python
class CTRNNConfig(NeuralRNNConfig):
    model_type = "ctrnn"

    def __init__(
        self,
        input_dim: int = 3,
        latent_dim: int = 64,       # Number of hidden units M
        output_dim: int = 3,        # Number of output classes
        dt: float | None = None,    # Euler step (None + alpha=None -> 100.0, i.e. alpha=1.0)
        tau: float = 100.0,         # Time constant
        alpha: float | None = None, # Euler update fraction; overrides dt/tau when given
        activation: str = "relu",   # Nonlinearity: relu, tanh, sigmoid, softplus,
                                    # leaky_relu/leakyrelu, elu, selu, gelu, silu/swish
        dale: bool = False,         # Dale constraint (E/I separation)
        ei_ratio: float = 0.8,      # Excitatory fraction (when dale=True)
        dale_signs: list[float] | None = None,  # Optional per-unit sign vector (+1 E / -1 I),
                                    # length latent_dim; implies dale=True and overrides
                                    # the global ei_ratio split (e.g. per-area 80/20 splits)
        trainable_h0: bool = False, # Trainable initial state
        sigma_rec: float = 0.0,     # Recurrent noise std (0 = off)
        noise_alpha_scaling: bool = False,  # True: noise std sqrt(2*alpha*sigma^2)
        nonlinearity_mode: str = "pre_activation",  # pre_activation | post_blend | rate
        **kwargs,
    ) -> None: ...
```

See *Nonlinearity mode*: `nonlinearity_mode` for the three update rules.

#### `EIRNNConfig`

```python
class EIRNNConfig(CTRNNConfig):
    model_type = "ei_rnn"

    def __init__(
        self,
        readout_e_only: bool = True,  # Readout from excitatory units only
        init_method: str = "kaiming", # Weight initialization method
        # All CTRNNConfig params inherited, with defaults:
        # dale=True, ei_ratio=0.8
        **kwargs,
    ) -> None: ...
```

- `readout_e_only`: When `True`, readout layer takes only excitatory units (first `e_size` units) as input. This matches the biological constraint that long-range projections are exclusively excitatory.
- `init_method`: Weight initialization method. `"kaiming"` uses Kaiming uniform with E/I balance scaling.

#### `CTRNNModel`

```python
@register_model("ctrnn")
class CTRNNModel(NeuralDynamicsModel):
    config_class = CTRNNConfig

    # Recurrence (default "pre_activation" mode):
    #   h = (1-alpha)*h + alpha * f(W_x*x + W_r*h + b)
    # "post_blend": h = f((1-alpha)*h + alpha*pre); "rate": r = f(h), h = (1-alpha)*h + alpha*(W_r*r + W_x*x + b)
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...
    def init_state(self, batch_size, device) -> Tensor: ...  # Uses trainable h0 if configured
```

#### `EIRNNModel`

```python
@register_model("ei_rnn")
class EIRNNModel(CTRNNModel):
    config_class = EIRNNConfig

    # Additional attributes:
    e_size: int  # Number of excitatory units (latent_dim * ei_ratio)
    i_size: int  # Number of inhibitory units (latent_dim - e_size)

    # Key differences from CTRNNModel:
    # 1. Readout from E units only (when readout_e_only=True)
    # 2. EI initialization: E columns scaled by I/E ratio for balance
    def readout(self, z_t) -> Tensor: ...  # z_t[:, :e_size] when readout_e_only
```

**Dale constraint**: When `dale=True`, recurrent weights are decomposed as `|W| @ diag(sign)` where the sign mask is fixed (first 80% excitatory, rest inhibitory).

**EI initialization**: E columns of the recurrent weight matrix are scaled by `(e_size / i_size)` to balance excitatory and inhibitory inputs to each unit.

**Readout**: When `readout_e_only=True` (default), only excitatory units are used for readout, matching the biological constraint that long-range cortical projections are exclusively excitatory.

---

### PLRNN Family

**Module**: `neuralrnn.models.plrnn`

Piecewise-linear RNN usually for dynamical systems reconstruction.

#### `ShallowPLRNNConfig`

```python
class ShallowPLRNNConfig(NeuralRNNConfig):
    model_type = "shallow_plrnn"

    def __init__(
        self,
        latent_dim: int = 3,           # Latent dimension M (= observation dim in DSR)
        hidden_dim: int = 50,          # Hidden dimension L
        input_dim: int = 0,            # External input dim K (0 = autonomous)
        output_dim: int | None = None, # Default: latent_dim (identity readout)
        observation: str = "identity", # Observation model
        autonomous: bool | None = None,# Inferred from input_dim==0 if None
        **kwargs,
    ) -> None: ...
```

#### `DendPLRNNConfig`

```python
class DendPLRNNConfig(ShallowPLRNNConfig):
    model_type = "dend_plrnn"
    def __init__(
        self,
        n_bases: int = 20,          # Number of spline bases B per latent unit
        use_clipping: bool = False, # Hard-clip basis expansion for bounded orbits
        clip_range: float | None = None,
        **kwargs,
    ) -> None: ...
```

#### `ALRNNConfig`

```python
class ALRNNConfig(ShallowPLRNNConfig):
    model_type = "alrnn"
    def __init__(
        self,
        n_linear: int = 1,          # Number of linear units; P = latent_dim - n_linear
        use_clipping: bool = False,
        clip_range: float | None = None,
        **kwargs,
    ) -> None: ...
```

#### `ShallowPLRNNModel`

```python
@register_model("shallow_plrnn")
class ShallowPLRNNModel(NeuralDynamicsModel):
    config_class = ShallowPLRNNConfig

    # Recurrence: z = A * z + W1 @ ReLU(W2 @ z + h2) + h1 [+ C @ s]
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...  # Identity: returns z_t

    # Analytic support
    supports_analytic_fixed_points = True
    def jacobian(self, z, *, inputs=None) -> Tensor:
        """J(z) = diag(A) + W1 @ diag(1[W2@z + h2 > 0]) @ W2"""
    def analytic_parameters(self) -> dict[str, Tensor]:
        """Returns {"A", "W1", "W2", "h1", "h2"} for the analytic fixed-point solver."""
```



#### `DendPLRNNModel`

```python
@register_model("dend_plrnn")
class DendPLRNNModel(NeuralDynamicsModel):
    config_class = DendPLRNNConfig

    # Recurrence:
    # z = A*z + W @ sum_b alpha_b ReLU(z - H_b) + h [+ C @ s]
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...  # Identity

    # Analytic support
    supports_analytic_fixed_points = True
    def jacobian(self, z, *, inputs=None) -> Tensor:
        """J(z) = diag(A) + W @ diag(sum_b alpha_b 1[z > H_b])"""
    def analytic_parameters(self) -> dict[str, Tensor]:
        """Returns effective {"A", "W1", "W2", "h1", "h2"} for the analytic solver."""
```

#### `ALRNNModel`

```python
@register_model("alrnn")
class ALRNNModel(NeuralDynamicsModel):
    config_class = ALRNNConfig

    # Recurrence:
    # z = A*z + W @ Phi*(z) + h [+ C @ s]
    # Phi*(z) = [z_1, ..., z_{M-P}, ReLU(z_{M-P+1}), ..., ReLU(z_M)]
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...  # Identity

    # Analytic support
    supports_analytic_fixed_points = True
    def jacobian(self, z, *, inputs=None) -> Tensor:
        """J(z) = diag(A) + W @ diag([1_{M-P}; 1[z_{-P:}>0]])"""
    def analytic_parameters(self) -> dict[str, Tensor]:
        """Returns effective {"A", "W1", "W2", "h1", "h2"} for the analytic solver."""
```

### Lowrank RNN Model

**Module**: `neuralrnn.models.lowrank`

Low-rank recurrent neural network where the recurrent connectivity matrix is factorized as 
$$W^{rec} = m \cdot n^T / N$$, 
constraining dynamics to a low-dimensional subspace spanned by columns of $m$. Ported from Dubreuil et al. (2022) *Nature Neuroscience* and Valente et al. (2022) *NeurIPS*. The same `LowrankRNNModel` class is used for both task-optimized training and inference from full-rank trajectories. 

**Motivation**: Unlike full-rank RNNs where $W^{rec} \in \mathbb{R}^{N \times N}$ has $N^2$ parameters, a low-rank RNN with rank $R \ll N$ has only $2NR$ recurrent parameters. This:
- Makes the network's computation **transparent**: activity projected onto the $R$ columns of $m$ reveals the low-dimensional dynamics
- Enables **population structure analysis**: neurons cluster naturally by their $(m_i, n_i, w^{in}_i, w^{out}_i)$ vectors
- Supports **resampling**: new networks can be generated from fitted Gaussian mixture distributions while preserving task performance

#### `LowrankRNNConfig`

```python
class LowrankRNNConfig(NeuralRNNConfig):
    model_type = "lowrank_rnn"

    def __init__(
        self,
        input_dim: int = 1,                    # Number of input channels
        latent_dim: int = 500,                 # Number of hidden units N
        output_dim: int = 1,                   # Number of output channels
        rank: int = 1,                         # Rank R of W_rec = m @ n^T / N
        alpha: float | None = None,            # Euler update fraction; overrides dt/tau when given
        sigma_rec: float = 0.05,               # Recurrent Gaussian noise std
        dt: float | None = None,              # Integration step (None + alpha=None -> 20.0)
        tau: float = 100.0,                   # Membrane time constant
        add_bias: bool = False,               # Whether b is trainable
        scale_by_hidden_size: bool = True,    # Divide rec/output terms by N
        activation: str = "tanh",             # Hidden activation: relu, tanh, sigmoid,
                                              # softplus, leaky_relu/leakyrelu, elu, selu,
                                              # gelu, silu/swish
        output_activation: str = "tanh",      # Readout activation: same supported names
        nonlinearity_mode: str = "rate",      # rate (native) | pre_activation | post_blend
        train_wi: bool = True,                # Selector: train wi (si frozen) or train si (wi frozen)
        train_wo: bool = True,                # Selector: train wo (so frozen) or train so (wo frozen)
        **kwargs,
    ) -> None: ...
```

**Freezing** uses the framework-wide `freeze_*` flags: `freeze_recurrent` freezes the low-rank
`m, n` factors, `freeze_h0` freezes the initial state. Note the family default **`freeze_h0=True`**
(the original code never trained h0) — pass `freeze_h0=False` to train it. The removed flags
`train_wrec`/`train_h0` are still accepted as deprecated aliases (mapped to `freeze_recurrent`/
`freeze_h0` with inverted logic, `DeprecationWarning`), so old checkpoints keep working.

**Parameter guide**:
- `rank`: Determines the dimensionality of the recurrent subspace. Rank 1 = line attractor, Rank 2 = plane with rotational dynamics, Rank 3+ = more complex manifolds.
- `scale_by_hidden_size` (default `True`): Matches both original codebases. When True, the recurrent term is divided by `N` and the output term is also divided by `N`.
- `activation` (default `"tanh"`): The original papers use tanh for both hidden and output activation.
- `nonlinearity_mode` (default `"rate"`): the family's native form `r = f(z + b)` with the bias
  inside `f`; in `"pre_activation"`/`"post_blend"` the bias moves into the drive term. Noise is
  always added after the Euler update, and the reference forward's step-0 no-bias rate
  asymmetry exists only in `"rate"` mode. See *Nonlinearity Placement* (§2).

#### `LowrankRNNModel`

```python
@register_model("lowrank_rnn")
class LowrankRNNModel(NeuralDynamicsModel):
    config_class = LowrankRNNConfig

    # ── Dynamics ──
    # r_t     = tanh(z_t + b)
    # rec_t   = r_t @ n @ m^T / N
    # z_{t+1} = z_t + sigma*xi_t + alpha*(-z_t + rec_t + x_t @ Wi_full)
    # y_t     = out_act(z_t) @ Wo_full / N
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...

    # ── Forward (override for precision) ──
    # return_dynamics=True → returns (output, trajectories) tuple
    # return_dynamics=False → returns DynamicsModelOutput
    def forward(self, inputs, *, initial_state=None, n_steps=None,
                return_states=True, return_dynamics=False): ...

    # ── Analysis utilities ──
    def svd_reparametrization(self) -> None: ...
    """Orthogonalize m columns via SVD of m @ n^T. Call before vector field analysis."""

    def clone(self) -> "LowrankRNNModel": ...
    """Deep copy for reference train() best-model tracking."""
```

**Key attributes** (for backward compat with reference analysis code):

| Attribute | Shape | Description |
|-----------|-------|-------------|
| `m` | `(N, R)` | Recurrent output directions (columns span the dynamic subspace) |
| `n` | `(N, R)` | Recurrent input directions |
| `wi` | `(input_dim, N)` | Input weight matrix (before scaling) |
| `wo` | `(N, output_dim)` | Output weight matrix (before scaling) |
| `b` | `(N,)` | Bias vector |
| `h0` | `(N,)` | Initial hidden state |
| `wi_full` | `(input_dim, N)` | Effective input weights after `si` scaling |
| `wo_full` | `(N, output_dim)` | Effective output weights after `so` scaling |
| `hidden_size` | `int` | Alias for `latent_dim` |
| `alpha` | `float` | Euler step size |
| `sigma_rec` | `float` | Noise standard deviation |

**Usage example** (see example 07 and 08 for the full tutorial):


**Key notes**:

- Analysis/plotting helpers (`train()`, `loss_mse()`, `accuracy_general()`, `phi_prime()`,
  `gmm_fit()`, `make_vecs()`, `pop_scatter_linreg()`, `overlap_matrix()`,
  `get_lower_tri_heatmap()`, `psychometric_matrices_mante()`) are defined locally
  in the notebook to keep the framework generic.

---

### Constrained RNN Model
**Module**: `neuralrnn.models.constrained_rnn`

CTRNN with hard structural masks on input/recurrent/output weights, plus three common constrained variants:

* spatially-embedded RNN (`se_rnn`), 
* sparse RNN (`sparse_rnn`), 
* modular RNN (`modular_rnn`).

#### `ConstrainedRNNConfig`

```python
class ConstrainedRNNConfig(CTRNNConfig):
    model_type = "constrained_rnn"

    def __init__(
        self,
        input_dim: int = 3,
        latent_dim: int = 64,
        output_dim: int = 3,
        dt: float | None = None,
        tau: float = 100.0,
        alpha: float | None = None,   # overrides dt/tau when given
        activation: str = "relu",
        rec_mask: list | np.ndarray | None = None,   # (M, M) recurrent mask
        in_mask: list | np.ndarray | None = None,    # (input_dim, M) input mask
        out_mask: list | np.ndarray | None = None,   # (M, output_dim) output mask
        nonlinearity_mode: str = "pre_activation",   # pre_activation | post_blend | rate
        **kwargs,
    ) -> None: ...
```

#### `SERNNConfig`

```python
class SERNNConfig(ConstrainedRNNConfig):
    model_type = "se_rnn"

    def __init__(
        self,
        grid_shape: tuple | list | None = None,      # e.g. (5, 5, 4) for 100 units in 3D
        embedding_dim: int | None = 3,               # 2 or 3
        distance_power: float = 1.0,
        se1_weight: float = 0.5,                     # spatial L1 coefficient
        comms_factor: float = 1.0,                   # communicability exponent (0 to disable)
        distance_metric: str = "euclidean",
        orthogonal_init: bool = True,
        **kwargs,
    ) -> None: ...
```

#### `SparseRNNConfig`

```python
class SparseRNNConfig(ConstrainedRNNConfig):
    model_type = "sparse_rnn"

    def __init__(
        self,
        sparsity: float = 0.1,                       # fraction of recurrent connections kept
        allow_self_connections: bool = False,
        seed: int | None = 42,
        **kwargs,
    ) -> None: ...
```

#### `ModularRNNConfig`

```python
class ModularRNNConfig(ConstrainedRNNConfig):
    model_type = "modular_rnn"

    def __init__(
        self,
        n_modules: int = 4,
        p_inter: float = 0.05,                       # inter-module connection probability
        intra_density: float = 1.0,                  # intra-module connection density
        allow_self_connections: bool = False,
        seed: int | None = 42,
        **kwargs,
    ) -> None: ...
```

#### `ConstrainedRNNModel`

```python
@register_model("constrained_rnn")
class ConstrainedRNNModel(CTRNNModel):
    config_class = ConstrainedRNNConfig

    # Recurrence applies rec_mask/in_mask; readout applies out_mask
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...

    def constraint_loss(self) -> Tensor: ...        # base returns 0; se_rnn overrides
```

#### `SERNNModel` / `SparseRNNModel` / `ModularRNNModel`

```python
@register_model("se_rnn")
class SERNNModel(ConstrainedRNNModel):
    config_class = SERNNConfig
    # constraint_loss() returns distance-weighted L1 + optional communicability
    def get_neuron_positions(self) -> np.ndarray: ...

@register_model("sparse_rnn")
class SparseRNNModel(ConstrainedRNNModel): ...

@register_model("modular_rnn")
class ModularRNNModel(ConstrainedRNNModel): ...
```

### Multi-Area RNN Model

Cascaded multi-area CTRNN (Kleinman et al. 2025, eLife). A thin adapter over
`ConstrainedRNNModel`: all dynamics are inherited; the family only generates
block-structured masks (dense intra-area, sparse excitatory-source inter-area
split into feedforward/feedback) and a per-area Dale sign vector. Weight
convention: `rec_mask[target, source]`; inter-area blocks connect only
adjacent areas and originate exclusively from the source area's E units.

#### `MultiAreaRNNConfig`

```python
class MultiAreaRNNConfig(ConstrainedRNNConfig):
    model_type = "multiarea_rnn"

    def __init__(
        self,
        area_sizes: tuple | list = (100, 100, 100),  # latent_dim = sum(area_sizes)
        ei_ratio: float = 0.8,          # E fraction *within each area*
        intra_density: float = 1.0,     # intra-area recurrent density
        ff_ee_density: float = 0.10,    # feedforward E->E density (adjacent areas)
        ff_ei_density: float = 0.02,    # feedforward E->I density
        fb_density: float = 0.05,       # feedback E->E density (0 = pure cascade)
        fb_ei_density: float = 0.0,     # feedback E->I density
        input_areas: tuple | list = (0,),  # areas receiving external input
        input_e_only: bool = False,
        output_area: int = -1,          # readout area (negative = from the end)
        output_e_only: bool = True,     # readout only from the output area's E units
        allow_self_connections: bool = True,
        rec_spectral_radius: float | None = 1.0,  # rescale effective |W|@dale
                                    # spectral radius at init (None = disable);
                                    # default framework init explodes under Dale
        spectral_norm_iters: int = 100,
        mask_seed: int = 42,
        **kwargs,
    ) -> None: ...
```

#### `MultiAreaRNNModel` and mask utilities

```python
@register_model("multiarea_rnn")
class MultiAreaRNNModel(ConstrainedRNNModel):
    config_class = MultiAreaRNNConfig
    area_slices: list[slice]            # per-area unit-index slices

    def area_states(self, states, area: int) -> Tensor: ...  # slice (..., M) to one area

# Pure mask builder (also used for the manual constrained_rnn construction path):
def build_multiarea_masks(area_sizes, input_dim, output_dim, ...) \
        -> (rec_mask, in_mask, out_mask, dale_signs): ...
def area_slices(area_sizes) -> list[slice]: ...
def area_ei_indices(area_sizes, ei_ratio) -> (dale_signs, e_indices, i_indices): ...
def rescale_effective_spectral_radius(model, target, iters=100): ...
    # Works on any ConstrainedRNNModel (manual-mask path uses it explicitly).
```

Masks are regenerated deterministically from `mask_seed` on load (same pattern
as `sparse_rnn` / `modular_rnn`); `area_sizes` etc. are serialized in
`config.json`.


#### `ConstrainedSupervisedObjective`

**Module**: `neuralrnn.train.objectives.constrained`

```python
class ConstrainedSupervisedObjective(SupervisedObjective):
    def __init__(self, task_type: str = "classification", constraint_weight: float = 0.0): ...
```

Adds `constraint_weight * model.constraint_loss()` to the supervised task loss. Use with `se_rnn`;
for hard-masked sparse/modular RNNs the standard `SupervisedObjective` is sufficient.

---

### Gain RNN Family

**Module**: `neuralrnn.models.gain_rnn`

`GainRNN`: per-neuron gains/biases parameterize the firing-rate map while connectivity can be hard-masked and/or frozen. 

 `StpRNN`: short-term plasticity acts as a *dynamic* gain parameterization (Masse et al. 2019 / Zhou & Buonomano 2024).

#### Rate map and gain placement

Every nonlinearity application goes through `rate_map(u)` (default gain=1, bias=0 ⇒ plain
activation, i.e. exact ConstrainedRNN behavior):

| `gain_position` | `rate_map(u)` | Semantics |
|---|---|---|
| `"outside"` (default) | `gain * act(u + bias)` | output gain ≡ presynaptic column scaling of the recurrent matrix (amplitude modulation; Beiran & Litwin-Kumar) |
| `"inside"` | `act(gain * u + bias)` | input gain ≡ slope modulation, saturation unchanged (Stroud et al.; use `activation="piecewise_tanh"`) |

The bias always sits inside `act`. Note: for ReLU with positive gains the two placements
are exactly equivalent (scale degeneracy — regularize if both placements are trained);
negative gains under Dale constraints flip a neuron's E/I identity.

Composition with `nonlinearity_mode`: `"rate"` (family default — state is a current, the
recurrence and the **readout** consume `rate_map(z)`), `"post_blend"`, `"pre_activation"`.

**Family deviations from the CTRNN base (documented and tested):**
- In `"rate"` mode the readout reads `rate_map(z)` instead of the raw state (connectome
  behavior; CTRNN's rate mode reads the state).
- `recurrence` accepts `x_t=None` for autonomous rollout (input term skipped entirely).
- `noise_position="post"` adds recurrent noise to the leaked blend before the final
  nonlinearity (state-level noise) instead of to the pre-activation; the std still follows
  `noise_alpha_scaling` (`sqrt(2α)·σ` when True).

#### `GainRNNConfig`

```python
class GainRNNConfig(ConstrainedRNNConfig):
    model_type = "gain_rnn"
    # Family defaults: nonlinearity_mode="rate", activation="softplus"
    def __init__(
        self,
        gain_position: str = "outside",        # outside | inside
        gain_init: float | array = 1.0,        # scalar or (M,)
        bias_init: float | array = 0.0,
        freeze_gain: bool = False,             # Layer-1 freeze vocabulary extensions
        freeze_bias: bool = False,
        noise_position: str = "pre",           # pre (CTRNN behavior) | post (state-level)
        positive_input_weights: bool = False,  # ReLU on input weights in forward
        positive_output_weights: bool = False, # ReLU on readout weights in forward
        activation_params: dict | None = None, # kwargs for get_activation (e.g. {"beta": 1.0})
        h0_init: float | array = 0.0,          # initial h0 value at construction
        **kwargs,                              # all ConstrainedRNN/CTRNN fields
    ) -> None: ...
```

#### `GainRNNModel`

```python
@register_model("gain_rnn")
class GainRNNModel(ConstrainedRNNModel):
    config_class = GainRNNConfig

    def rate_map(self, u) -> Tensor: ...          # parameterized firing-rate map
    def firing_rate(self, z) -> Tensor: ...       # alias (firing-rate API naming)
    def get_firing_rates(self, states) -> Tensor: ...
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...         # rate mode: from rate_map(z)
```

Freeze groups add `gains` and `biases` to the base four. 

#### `StpRNNConfig`

Short-term plasticity as a dynamic gain: the effective presynaptic gain is
`syn_x * syn_u` (Tsodyks–Markram rate form, cell-specific per presynaptic neuron):

```
syn_x' = syn_x + (dt/tau_x)(1 - syn_x) - dt_sec * syn_u * syn_x * r
syn_u' = syn_u + (dt/tau_u)(U_eff - syn_u) + dt_sec * U_eff * (1 - syn_u) * r
U_eff  = clamp(stp_alpha * U, 0, 1);      rec_in = r * syn_x' * syn_u'
```

`dt` in ms, `dt_sec = dt/1000` (release terms assume rates in spikes/s). STP dynamics use
the physical `dt` and ignore an explicit `alpha` override, so `dt` is required (the model
raises when `config.dt is None`). Family defaults reproduce the notebook-11 model
(Masse 2019 style): `post_blend` + `relu` + `noise_position="post"` +
`noise_alpha_scaling=True` + positive input/output weights + `h0_init=0.1` + frozen static
gain/bias + `dt=10, tau=100`.

```python
class StpRNNConfig(GainRNNConfig):
    model_type = "stp_rnn"
    def __init__(
        self,
        stp_tau_x: float | array = 200.0,      # depression tau (ms); scalar or (M,)
        stp_tau_u: float | array = 1500.0,     # facilitation tau (ms)
        stp_U: float | array = 0.2,            # baseline release probability
        stp_init: str = "constant",            # constant | alternating | random
        tau_x_fac=1500.0, tau_u_fac=200.0, U_fac=0.15,      # "alternating" (nb11)
        tau_x_dep=200.0, tau_u_dep=1500.0, U_dep=0.45,
        stp_U_mean=0.5, stp_U_std=0.17, stp_U_min=0.001, stp_U_max=0.99,   # "random" (Zhou 2024)
        stp_tau_mean=1000.0, stp_tau_std=330.0, stp_tau_min=100.0, stp_tau_max=3000.0,
        stp_seed: int | None = None,
        stp_alpha: float | array = 1.0,        # neuromodulator cue (runtime buffer)
        freeze_stp: bool = True,               # both reference papers never train STP
        init_method: str = "default",          # "gamma" = notebook-11 gamma init
        gamma_shape_exc=0.1, gamma_shape_inh=0.2, gamma_scale=1.0,
        init_seed: int | None = None,
        **kwargs,
    ) -> None: ...
```

#### `StpRNNModel`

```python
@register_model("stp_rnn")
class StpRNNModel(GainRNNModel):
    config_class = StpRNNConfig

    # Latent state is [h, syn_x, syn_u] (3M). forward returns states = h only
    # (B,T,M) and extras = {"syn_x", "syn_u"}.
    def recurrence(self, x_t, z_prev, *, inputs=None):
        """(B,3M) -> (B,3M); analysis fallback (B,M) treats syn_x=syn_u=1 -> (B,M)."""
    def init_state(self, batch_size, device) -> Tensor: ...   # [h0, 1, U_eff] steady state
    def set_stp_alpha(self, value) -> None: ...   # trial-level cue; scalar or (M,)
    def get_stp_alpha(self) -> Tensor: ...
    @staticmethod
    def synaptic_efficacy(extras) -> Tensor: ...  # syn_x * syn_u
    def forward_with_dropout(self, inputs, ...): ...  # h-only dropout override
```

Additional freeze group `stp` (`stp_tau_x`/`stp_tau_u`/`stp_U`). Notebook-11 parity
details: `input2h.bias` is zeroed and frozen (the reference model has no input bias);
`init_method="gamma"` reproduces the reference weight init. Helper
`make_stp_masks(latent_dim, output_dim, ei_ratio, no_self_connections, readout_e_only)`
builds the rec/out masks (zero diagonal, E-only readout) in the framework's conventions.

**Analysis caveat**: fixed-point / linearization tools call `recurrence` with M-dim
states, so they analyze the frozen-efficacy (syn_x = syn_u = 1) M-dim map, not the full
3M system — interpret fixed points accordingly. `forward(initial_state=...)` requires the
full (B, 3M) state and raises otherwise. `stp_alpha` is a runtime buffer: the config field
is only its initial value, and `save/load` restores the buffer from the checkpoint.

---

### Latent Circuit Model

**Module**: `neuralrnn.models.latent_circuit`

Low-dimensional recurrent circuit embedded in high-dimensional neural space via orthonormal matrix Q (Cayley transform). Ported from Langdon & Engel (2025), Nature Neuroscience.

#### `LatentCircuitConfig`

```python
class LatentCircuitConfig(NeuralRNNConfig):
    model_type = "latent_circuit"

    def __init__(
        self,
        input_dim: int = 6,         # Task input dimension K
        latent_dim: int = 8,        # Number of latent nodes n
        output_dim: int = 2,        # Task output dimension
        embedding_dim: int = 50,    # High-dimensional RNN size N
        dt: float | None = None,  # Discretization step in ms (None + alpha=None -> 40 ms)
        tau: float = 200.0,         # Time constant (ms), alpha = dt/tau
        alpha: float | None = None, # Euler update fraction; overrides dt/tau when given
        sigma_rec: float = 0.15,    # Recurrent noise std
        activation: str = "relu",   # Recurrence nonlinearity: relu, tanh, sigmoid,
                                    # softplus, leaky_relu/leakyrelu, elu, selu, gelu,
                                    # silu/swish. Connectivity masks in apply_constraints()
                                    # remain hard ReLU constraints regardless.
        nonlinearity_mode: str = "pre_activation",  # pre_activation | post_blend | rate
        **kwargs,
    ) -> None: ...
```

#### `LatentCircuitModel`

```python
@register_model("latent_circuit")
class LatentCircuitModel(NeuralDynamicsModel):
    config_class = LatentCircuitConfig

    # Recurrence (default "pre_activation" mode; noise always sqrt(2α)·σ on pre):
    #   x_t = (1-α) x_{t-1} + α f(w_rec x_{t-1} + w_in u_t + noise)
    # "post_blend": x_t = f((1-α)x + α·pre); "rate": r = f(x), x_t = (1-α)x + α·(w_rec r + w_in u)
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...

    # Embedding
    @property
    def embedding_matrix(self) -> Tensor:   # Q of shape (n, N), orthonormal
    def embed(self, x: Tensor) -> Tensor:   # x @ Q: latent -> high-dim
    def project(self, y: Tensor) -> Tensor: # y @ Q^T: high-dim -> latent

    # Constraints (call after each gradient step)
    def apply_constraints(self) -> None: ...  # Recompute Q, reapply masks
```

---

### Gated RNN Models (GRU / LSTM)

**Module**: `neuralrnn.models.gated_rnn`

Single-layer gated recurrent models (`nn.GRU` / `nn.LSTM`) that take **raw inputs directly**
(no input projection, unlike ctrnn/plrnn-style families), plus a linear readout.
Two `model_type`s live in this one directory:

| `model_type` | Config / Model | Purpose |
|---|---|---|
| `gated_rnn` | `GatedRNNConfig` / `GatedRNNModel` | General GRU/LSTM modeling (e.g. gate-level interpretability à la Yang et al. 2020 LSTM) |
| `tiny_rnn` | `TinyRNNConfig` / `TinyRNNModel` | GRU specialization for behavioral fitting (Ji-An, Benna & Mattar 2025, Nature) |

The recurrent module is registered under a type-dependent attribute (`model.gru` /
`model.lstm`, generic access via the `model.rnn` property), so legacy `tiny_rnn`
checkpoints with `gru.*` state-dict keys keep loading unchanged.

#### `GatedRNNConfig`

```python
class GatedRNNConfig(NeuralRNNConfig):
    model_type = "gated_rnn"

    def __init__(
        self,
        input_dim: int = 1,
        latent_dim: int = 32,
        output_dim: int = 1,
        rnn_type: str = "GRU",       # "GRU" or "LSTM" (case-insensitive)
        trainable_h0: bool = False,  # Trainable initial hidden state
        trainable_c0: bool = False,  # Trainable initial cell state (LSTM only)
        dtype: str = "float32",      # "float32" | "float64"
        **kwargs,
    ) -> ...
```

#### `GatedRNNModel`

```python
@register_model("gated_rnn")
class GatedRNNModel(NeuralDynamicsModel):
    config_class = GatedRNNConfig

    @property
    def rnn(self) -> nn.Module: ...  # self.gru or self.lstm

    # Manual single-step gate equations (analysis-compatible)
    def recurrence(self, x_t, z_prev, *, inputs=None) -> Tensor: ...
    def readout(self, z_t) -> Tensor: ...
    def init_state(self, batch_size, device="cpu") -> Tensor: ...

    # Efficient full-sequence forward (uses nn.GRU / nn.LSTM internally)
    def forward(self, inputs, ...) -> DynamicsModelOutput: ...

    # L1 norm of recurrent weights (weight_hh), for BehavioralObjective
    def get_l1_loss(self) -> Tensor: ...
```

**LSTM state convention** (packed state, same precedent as `stp_rnn`): `init_state`
returns `[h0, c0]` of width `2*M`; `recurrence` accepts either the packed `(B, 2M)`
state or a plain hidden state `(B, M)` (cell state falls back to zeros, for analysis
tools) and returns packed `(B, 2M)`; `forward` reports `states` as the hidden
sequence `(B, T, M)`.

Freeze groups: `input` / `recurrent` map to the cell's `weight_ih_l0` / `weight_hh_l0`
(+ biases) under the type-dependent module name; `output` covers `readout_layer.*` /
`readout_coef`; `h0` covers `h0` and `c0`.

#### `TinyRNNConfig` / `TinyRNNModel`

`TinyRNNConfig(GatedRNNConfig)` with `model_type = "tiny_rnn"` forces GRU and adds the
paper-specific fields (signature unchanged from the legacy `models/tiny_rnn` module):

```python
class TinyRNNConfig(GatedRNNConfig):
    model_type = "tiny_rnn"

    def __init__(
        self,
        input_dim: int = 3,         # [action, stage2, reward]
        latent_dim: int = 2,        # Hidden units (1-4 typically)
        output_dim: int = 2,        # Number of actions
        rnn_type: str = "GRU",      # only "GRU" is supported by TinyRNNModel
        readout_FC: bool = True,    # Fully-connected vs diagonal readout
        trainable_h0: bool = False, # Trainable initial hidden state
        output_h0: bool = False,    # Prepend h0 readout to outputs (T+1 length)
        l1_weight: float = 1e-5,    # L1 regularization on recurrent weights
        dtype: str = "float32",
        **kwargs,
    ) -> ...
```

`TinyRNNModel(GatedRNNModel)` only validates `rnn_type == "GRU"` and, when
`readout_FC=False`, swaps the FC readout for a diagonal `readout_coef`
(requires `latent_dim == output_dim`). State-dict keys are identical to the legacy
module (`gru.*` + `readout_layer.*` or `readout_coef` + `h0`), so existing
checkpoints load without migration.

**Note**: Input is batch-first `(B, T, input_dim)`. With `output_h0=True` (matching the original tinyRNN implementation), the input at each trial is the **current** trial's `[action, stage2, reward]`, and the target is the **current** trial's action. Because the model prepends a readout of the initial hidden state `h0`, the effective alignment is `readout(h0)` → `action_0` and `readout(h_t)` → `action_t`. The legacy shifted-input convention (`input[t] = previous trial's observation`) is available via `input_format='shifted'` but performs worse with `output_h0=True` because the last observation is never fed into the network.

---

## 6. Data Layer

### `BaseDataset` & `StandardScaler`

**Module**: `neuralrnn.data.base`

```python
class BaseDataset(Dataset):
    """Base class for all datasets. Subclasses implement __len__/__getitem__
    returning standard batch dicts, or sample_batch() for random subsequence sampling."""

    kind: str = ""              # "neurogym" / "timeseries" / "behavioral" / "trajectory"
    input_dim: int = 0
    output_dim: int = 0
    normalizer: Any = None      # StandardScaler or None

    def sample_batch(self) -> dict[str, Tensor]:
        """Sample one batch. Default: __getitem__ + stack; DSR subclasses override."""

    def __iter__(self) -> Iterator[dict]:
        """Infinite random batch iterator (DSR style)."""
```

```python
class StandardScaler:
    """Z-score normalizer with inverse transform for analysis."""

    def fit(self, x: Tensor) -> StandardScaler: ...
    def transform(self, x: Tensor) -> Tensor: ...
    def inverse_transform(self, x: Tensor) -> Tensor: ...
    def fit_transform(self, x: Tensor) -> Tensor: ...
```


### `NeurogymDataset`

**Module**: `neuralrnn.data.neurogym_dataset`

For Paradigm A (task-optimized RNN). Wraps `neurogym.Dataset` to produce standard batch dicts. Optional dependency: `pip install 'neuralrnn[neurogym]'`.

```python
class NeurogymDataset(BaseDataset):
    kind = "neurogym"

    def __init__(self, env, dataset, input_dim, output_dim,
                 batch_size=16, seq_len=100) -> None: ...

    @classmethod
    def from_task(cls, task: str, *, batch_size=16, seq_len=100,
                  dt=100, timing=None, **env_kwargs) -> "NeurogymDataset":
        """Construct from a neurogym task name.
        Example: NeurogymDataset.from_task("PerceptualDecisionMaking-v0", dt=100)
        """

    def sample_batch(self) -> dict[str, Tensor]:
        """Returns {"inputs": (B,T,input_dim), "targets": (B,T), "mask": None}"""

    def task_input(self, kind="stimulus") -> Tensor:
        """Return the task-condition input for fixed-point analysis (e.g. 0-coherence mean)."""
```

### `CustomDataset`

**Module**: `neuralrnn.data.custom_dataset`

For importing user-generated data (numpy arrays or torch tensors) into the framework. Supports three use cases:

1. **Supervised (Paradigm A)**: input-output pairs for task optimization
2. **Reconstruction (Paradigm B)**: observed trajectories for activity reconstruction / DSR, with optional external inputs, behavioral targets, and loss mask
3. **Free-running generation**: input-only data for model rollout evaluation

```python
class CustomDataset(BaseDataset):
    """User-generated dataset for custom inputs, outputs, and optional observations.

    Supports two modes:
      - "supervised": inputs + targets for task optimization (Paradigm A)
      - "reconstruction": observed activity for DSR / activity reconstruction
        (Paradigm B), with optional external inputs, behavioral targets, and mask.

    Batch format:
      Paradigm A (supervised):
        {"inputs": (B,T,input_dim), "targets": (B,T,output_dim), "mask": (B,T)|None}
      Paradigm B (reconstruction):
        {"activity": (B,T,N), "inputs": (B,T,K)|None, "targets": (B,T,O)|None,
         "mask": (B,T)|None}
        where "activity" is the observed trajectory and "inputs" are external/task inputs.
    """

    def __init__(
        self,
        inputs: np.ndarray | Tensor,            # (T, input_dim) or (T,)
        targets: np.ndarray | Tensor = None,    # (T, output_dim) or (T,); optional
        internal_states: np.ndarray | Tensor = None,  # (T, latent_dim); deprecated, unused
        external_inputs: np.ndarray | Tensor = None,  # (T, K); optional external inputs
        mask: np.ndarray | Tensor = None,       # (T,) or (T,1); optional mask
        sequence_length: int = 200,              # Subsequence length for slicing
        batch_size: int = 16,                    # Batch size for sample_batch
        mode: str = "auto",                      # "supervised" / "reconstruction" / "auto"
        normalize: bool = False,                 # Z-score normalize inputs/activity
        normalize_externals: bool = False,       # Normalize external_inputs independently
        test_fraction: float = 0.0,              # Fraction held out for test set
        seed: int = 0,                           # RNG seed for train/test split
    ) -> None: ...

    @classmethod
    def from_arrays(cls, inputs, targets=None, internal_states=None,
                    external_inputs=None, mask=None, **kwargs) -> "CustomDataset":
        """Convenience constructor from numpy arrays or torch tensors.
        Accepts 1D (T,), 2D (T,D), or 3D (B,T,D) arrays. 3D arrays are
        reshaped to (B*T, D) for slicing into subsequences.
        """

    @classmethod
    def from_dict(cls, data: dict, **kwargs) -> "CustomDataset":
        """Construct from a dict with keys "inputs", "targets", "external_inputs",
        "mask". Useful for loading from .npz or pickle files."""

    @classmethod
    def from_npz(cls, path: str, **kwargs) -> "CustomDataset":
        """Load from a .npz file. Keys: "inputs", "targets" (optional),
        "external_inputs" (optional), "mask" (optional)."""

    @classmethod
    def from_mat(cls, path: str, variable_map: dict | None = None, **kwargs) -> "CustomDataset":
        """Load from a MATLAB .mat file.
        variable_map: dict mapping expected keys ("inputs","targets",...) to .mat variable names.
        If None, uses default names "inputs","targets","external_inputs","mask".
        """

    def sample_batch(self) -> dict[str, Tensor]:
        """Sample a random batch. Keys depend on mode:
        - supervised: {"inputs", "targets", "mask"}
        - reconstruction: {"activity", "inputs"|None, "targets"|None, "mask"|None}
        """

    @property
    def test_set(self) -> "CustomDataset | None":
        """The held-out test fraction (if test_fraction > 0), as a separate CustomDataset."""

    @property
    def activity(self) -> Tensor | None:
        """Observation trajectory (reconstruction mode). Alias for self.X."""
```

**Usage Examples**:

```python
import numpy as np
from neuralrnn.data.custom_dataset import CustomDataset

# --- Paradigm A: Supervised task data ---
inputs = np.random.randn(1000, 10, 3)   # 1000 trials, 10 steps, 3 features
targets = np.random.randint(0, 2, (1000, 10))  # binary choice per step
ds = CustomDataset.from_arrays(inputs, targets=targets, mode="supervised", batch_size=32)

# --- Paradigm B: DSR with observed trajectory (teacher forcing) ---
trajectory = np.load("my_lorenz.npy")   # (50000, 3)
ds = CustomDataset.from_arrays(trajectory, mode="reconstruction", sequence_length=200)

# --- Paradigm B: activity reconstruction with behavior targets ---
trajectory = np.load("my_trajectory.npy")       # (50000, 3)
behavior = np.load("my_behavior.npy")           # (50000, 1)
ext_inp = np.load("my_inputs.npy")              # (50000, 2)
ds = CustomDataset.from_arrays(
    trajectory, targets=behavior, external_inputs=ext_inp,
    mode="reconstruction", sequence_length=200, normalize=True
)

# --- From .npz file ---
ds = CustomDataset.from_npz("my_data.npz", sequence_length=150, batch_size=8)

# --- Use with Trainer ---
from neuralrnn import Trainer, TrainingArguments, TeacherForcingObjective
Trainer(model, ds, TeacherForcingObjective(alpha=0.1),
        TrainingArguments(max_steps=5000)).train()
```

### `CognitiveTaskDataset`

**Module**: `neuralrnn.data.cognitive_task_dataset`

Wraps cognitive task generators for Paradigm A. Provides a unified interface for training low-rank RNNs and other task-optimized models on cognitive tasks.

```python
class CognitiveTaskDataset(BaseDataset):
    kind = "cognitive_task"

    def __init__(
        self,
        inputs: Tensor,          # (N, T, input_dim)
        targets: Tensor,         # (N, T, output_dim)
        mask: Tensor,            # (N, T, output_dim) boolean
        conditions: list,        # Per-trial metadata dicts
        task_name: str = "",     # Task identifier
        batch_size: int = 128,   # Batch size for sample_batch()
    ) -> None: ...

    @classmethod
    def from_task(cls, task_name: str, batch_size: int = 128, **kwargs) -> "CognitiveTaskDataset":
        """Create from a named task generator in TASK_REGISTRY."""

    def sample_batch(self) -> dict[str, Tensor]:
        """Returns {"inputs": (B,T,input_dim), "targets": (B,T,output_dim), "mask": (B,T,output_dim)}"""
```

**Available task generators** (in `neuralrnn.data.tasks.TASK_REGISTRY`). For a full catalog including parameter defaults, timing, overlap analysis, and notebook usage, see [`task`](tasks.md).

| Key | Task | Input | Output | Description |
|-----|------|-------|--------|-------------|
| `rdm` | Random Dot Motion | 1 | 1 | Integrate noisy coherence signal; report sign |
| `two_afc` | Two-Alternative Forced Choice | 1 | 1 | Backward-compatible alias for `rdm` |
| `raposo` | Multisensory Decision | 4 | 1 | Attend to visual/auditory/both modalities |
| `dms` | Delayed Match-to-Sample | 2 | 1 | Judge if two sequential A/B symbols match |
| `dms_continuous` | Delayed Match-to-Sample (continuous) | 4 | 2 | Match-to-sample with continuous coherences |
| `wm_angle` | Parametric WM (angle) | 2 | 2 | Remember and reproduce a circular angle |
| `parametric_wm` | Parametric WM (angle) | 2 | 2 | Backward-compatible alias for `wm_angle` |
| `wm_frequency` | Parametric WM (frequency) | 1 | 1 | Compare two frequencies across delay |
| `romo` | Parametric WM (frequency) | 1 | 1 | Backward-compatible alias for `wm_frequency` |
| `lr_mante` | Ctx Decision (low-rank) | 4 | 1 | Context-dependent integration of color/motion (low-rank format) |
| `mante` | Ctx Decision (Mante 2013) | 6 | 2 | Context-dependent decision with 2 readout channels |
| `siegel_miller` | Ctx Decision (Siegel 2015) | 6 | 2 | Backward-compatible alias for `mante` |
| `multitask_yang` | Yang 20-task set | 85 | 33 | 20 simultaneous cognitive tasks with one-hot rule input |
| `multitask_flexible` | Driscoll 15-task set | 20 | 3 | 15 flexible tasks with 2D circular stimuli/responses |
| `checkerboard` | Checkerboard decision (Kleinman 2025) | 4 | 2 | Report majority color by reaching to the matching target; color/direction decisions independent; 10% catch trials |

**Multitask dataset wrappers**:
```python
from neuralrnn.data.tasks.multitask_yang_dataset import MultitaskYangDataset
from neuralrnn.data.tasks.multitask_flexible_dataset import MultitaskFlexibleDataset

# Yang et al. (2019) — contextdm1/contextdm2 oversampled 5x by default
yang_ds = MultitaskYangDataset(batch_size=64, rule_prob_map={"contextdm1": 5.0, "contextdm2": 5.0})

# Driscoll et al. (2024) — contextdelaydm1/contextdelaydm2 oversampled 5x by default
flex_ds = MultitaskFlexibleDataset(batch_size=64)
```

**Usage**:
```python
from neuralrnn.data import CognitiveTaskDataset

# Create from task registry
ds = CognitiveTaskDataset.from_task("rdm", num_trials=800, seed=42)

# Or construct directly from tensors
ds = CognitiveTaskDataset(inputs=x, targets=y, mask=mask, conditions=[],
                          task_name="custom", batch_size=32)
```

### `ReconstructionDataset`

**Module**: `neuralrnn.data.reconstruction_dataset`

Unified Paradigm-B dataset holding pre-computed teacher data for activity
reconstruction: task inputs, recorded teacher activity (hidden states or
firing rates), and optionally teacher behavioral outputs and a loss mask.
Also supports single-trajectory DSR time series (e.g. Lorenz-63) via
`from_timeseries`. `kind = "reconstruction"`.

```python
class ReconstructionDataset(BaseDataset):
    def __init__(
        self,
        inputs: torch.Tensor,            # (N, T, K) — task inputs
        activity: torch.Tensor,          # (N, T, A) — recorded teacher activity
        targets: torch.Tensor | None,    # (N, T, O) — teacher behavioral output
        mask: torch.Tensor | None,       # (N, T) or (N, T, 1) — loss mask
        batch_size: int = 128,
    )
```

`sample_batch()` returns a dict with keys `"inputs"`, `"activity"`, plus
`"targets"` / `"mask"` when provided at construction.

**Constructors**:

```python
# From a trained teacher RNN run on a task dataset. The task dataset must
# expose get_all_trials() (dict with "inputs" + optional "targets"/"mask")
# or .inputs (+ optional .targets/.mask).
ds = ReconstructionDataset.from_rnn_and_task(
    rnn_model, task_dataset, batch_size=128, device="cpu",
    activity_fn=None,            # None → hidden states (out.states);
                                 # "firing_rates" → model.get_firing_rates(out.states);
                                 # callable(model, out) -> Tensor
    record_targets=True,         # store teacher readout as targets
)

# From a single (T, N) observation trajectory (DSR, e.g. Lorenz-63).
# Windows are sliced lazily at sample_batch() time; batches use the unified
# keys "activity" = (B, T, N) observation windows and "inputs" = (B, T, K)
# external-input windows (only when external_inputs is given).
ds = ReconstructionDataset.from_timeseries(
    data,                        # (T, N) array
    external_inputs=None,        # optional (T, K) array, must match T
    sequence_length=200,
    batch_size=16,
    normalize=False,             # StandardScaler on the series
    test=None,                   # held-out series (exposed as .test, not sliced)
    dt=None,
)
# Exposed attributes in timeseries mode:
# .X (normalized series), .T, .N, .dim, .test, .normalizer, .sequence_length, .dt

# Registry loader entry point (used by load_dataset("lorenz63", ...)):
ds = ReconstructionDataset.from_npy(train_path, test_path=None, dt=None, **kwargs)
```

`__len__`: number of stored trials, or `T - sequence_length` in timeseries mode.

Typical pairings: `ReconstructionObjective` (teacher activity/behavior fit)
for trial-aligned data, `TeacherForcingObjective` (GTF) for timeseries data.

### `ContingencyDataset`

**Module**: `neuralrnn.data.contingency_dataset` — registered name `"contingency"`,
kind `"rl_experiment"`.

Simulated Pavlovian contingency experiment for value-RNN (critic-only TD) research
(port of Qian & Burrell 2024 `value_rnn/tasks/contingency.py`; tutorial:
`notebook/19_value_rnn_paradigmA.ipynb`). Each trial: ITI (geometric, truncated
`[8, 20]`, plus `iti_min=20`) → one-hot cue → ISI (`rew_times`, default 8 steps)
→ reward (probability/size per cue, timing jitter ±`jitter`). Inputs: cue channels
+ reward channel (`input_dim = n_cues + 1 = 4`); target: reward channel.
Modes: `"conditioning"` / `"degradation"` / `"cue-c"` set `rew_probs` / `cue_shown`
(paper values: `[.75,0,0]`/`[.75,0,.75]` × cue C hidden or shown).

```python
ds = load_dataset("contingency", mode="conditioning", ntrials=10000,
                  ntrials_per_episode=20, batch_size=12, seed=0)
batch = ds.sample_batch()   # {"inputs": (B,T,4), "targets": (B,T,1), "mask": (B,T,1)}
ds.episodes                 # list of episodes = lists of trial dicts (metadata)
ds.episode_arrays(i)        # concatenated (X, y) of one episode
ds.sample_trials(n)         # Trials object, single complete trials
```

### Registry & `load_dataset`

**Module**: `neuralrnn.data.registry`

```python
@dataclass
class DatasetSpec:
    kind: str                    # "neurogym" / "timeseries" / "behavioral" / "trained_rnn"
    loader: str | None = None    # "module:function" loader path
    url: str | None = None       # Download URL
    files: dict[str, str] | None = None  # Logical name -> filename mapping
    filename: str | None = None  # Single file download name
    unpack: str | None = None    # None / "zip" / "tar"
    sha256: str | None = None    # Checksum
    task: str | None = None      # neurogym task name
    extra: dict[str, Any] = field(default_factory=dict)

DATASET_REGISTRY: dict[str, DatasetSpec]  # Global registry

def load_dataset(name: str, **overrides):
    """Unified entry: lookup registry -> download/cache -> instantiate dataset.
    overrides are passed through to the loader (e.g. sequence_length, batch_size)."""
```

**Built-in registered datasets**:

| Name | Kind | Description |
|------|------|-------------|
| `"lorenz63"` | timeseries | Lorenz 63 attractor (CNS2023 benchmark) |
| `"perceptual_decision_making"` | neurogym | Perceptual decision making task |
| `"dms_lowrank_rank2"` | trained_rnn | Rank-2 DMS network (Harvard Dataverse) |
| `"bartolo_monkey"` | behavioral | Bartolo monkey probabilistic reversal learning (Ji-An et al. 2025) |

### Download Utilities

**Module**: `neuralrnn.data.download`

```python
def cache_root() -> Path:
    """Returns the dataset cache directory.
    Priority: NEURALRNN_CACHE env var -> ~/.cache/neuralrnn/datasets"""

def ensure_files(spec: DatasetSpec) -> dict[str, str]:
    """Ensure spec's files are ready (download/cache/verify/extract).
    Returns {logical_name: local_absolute_path}."""
```

---

## 7. Training Layer

### `TrainingArguments`

**Module**: `neuralrnn.train.training_args`

```python
@dataclass
class TrainingArguments:
    # Optimization
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    max_steps: int = 1000
    batch_size: int = 16
    grad_clip_norm: float | None = 1.0   # Gradient clipping; None to disable
    optimizer: str = "adam"               # "adam" / "adamw" / "sgd"

    # Scheduling
    lr_scheduler: str | None = None       # None / "cosine" / "step"
    warmup_steps: int = 0

    # Logging / evaluation / checkpointing
    log_every: int = 50
    eval_every: int | None = None         # None = no eval during training
    save_every: int | None = None
    output_dir: str = "./outputs"
    device: str = "cpu"                   # "cpu" / "cuda" / "cuda:0"
    seed: int = 0

    # Dropout (hidden-state regularization during training)
    # Ported from trainRNNbrain: mask sampled once per forward pass ("dead neuron" strategy).
    # Recommended range: 0.05–0.2. Default 0 = disabled.
    dropout_rate: float = 0.0
    dropout_sampling: str = "uniform"     # "uniform" / "participation" / "output_weights"
    dropout_beta: float = 1.0            # Softmax temperature for non-uniform sampling

    # Forcing annealing (GTF / teacher forcing)
    anneal_forcing: bool = False
    forcing_start: float = 1.0
    forcing_end: float = 0.0

    # Early stopping & best-model saving
    early_stop_loss: float | None = None   # Stop when training loss drops below this
    keep_best: bool = False                # Restore lowest training-loss checkpoint
    # Metric-based early stopping (requires eval_fn + eval_every)
    eval_metric: str | None = None         # Key in eval_fn dict to track
    greater_is_better: bool = False        # Whether eval_metric is maximized
    early_stopping_patience: int | None = None  # Eval checks without improvement before stop

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict: ...
```

### `Trainer`

**Module**: `neuralrnn.train.trainer`

Universal training loop. Paradigm-agnostic — paradigm differences are entirely determined by the `Objective`.

```python
class Trainer:
    def __init__(
        self,
        model: NeuralDynamicsModel,
        dataset,                            # BaseDataset with sample_batch()
        objective: Objective,               # Determines the training paradigm
        args: TrainingArguments | None = None,
        eval_fn: Callable[[NeuralDynamicsModel], dict] | None = None,
    ) -> None: ...

    def train(self) -> list[dict]:
        """Run the training loop. Returns history of log dicts."""

    def evaluate(self) -> dict:
        """Run eval_fn on the model."""

    def save_checkpoint(self, step: int) -> str:
        """Save model + optimizer state. Returns checkpoint path."""
```

**Training loop internals**:

1. Each step: `batch = dataset.sample_batch()` → move to device
2. Optional forcing annealing (for GTF)
3. `loss, logs = objective.compute_loss(model, batch)`
4. Backward + optional gradient clipping
5. Optimizer step + optional LR scheduler
6. Periodic logging, evaluation, checkpointing

### Objectives

**Module**: `neuralrnn.train.objectives`

All objectives inherit from:

```python
class Objective:
    def compute_loss(self, model: NeuralDynamicsModel,
                     batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        """Returns (scalar_loss, log_dict). Trainer backprops the loss."""

    def set_forcing(self, alpha: float) -> None:
        """Optional: called by Trainer for forcing annealing."""
```

Objectives can be registered by name and built through the factory:

```python
from neuralrnn import build_objective, OBJECTIVE_REGISTRY, register_objective

obj = build_objective("supervised", task_type="classification")
```

The same factory is also exposed as ``AutoObjective.from_name`` for symmetry with ``AutoConfig`` / ``AutoModel``:

```python
from neuralrnn import AutoObjective

obj = AutoObjective.from_name("teacher_forcing", alpha=0.1)
```

#### `SupervisedObjective` (Paradigm A)

```python
class SupervisedObjective(Objective):
    def __init__(self, task_type: str = "classification"):
        """task_type: "classification" (CrossEntropy) or "regression" (MSE).

        Batch shapes:
          - inputs:  (B, T, K)
          - targets: (B, T)     for classification, integer class indices
          - targets: (B, T, O)  for regression, continuous values
          - mask:    (B, T) or (B, T, O), optional

        Decision tasks can use either form: integer labels with argmax accuracy,
        or signed continuous targets (e.g. +1 / -1) with accuracy_general().

        output_h0 alignment: for models whose config sets output_h0=True
        (e.g. tiny_rnn), outputs carry one extra leading step (readout of the
        initial state); when outputs.shape[1] == targets.shape[1] + 1 the
        leading step is dropped automatically before the loss.
        """
```

#### `RegularizedSupervisedObjective` (Paradigm A with regularizers)

```python
class RegularizedSupervisedObjective(SupervisedObjective):
    def __init__(
        self,
        task_type: str = "classification",
        activity_weight: float = 0.0,      # coefficient for E[h^2]
        weight_weight: float = 0.0,        # coefficient for L2 weight penalty
        weight_patterns: list[str] | None = None,
        weight_reduce: str = "mean",       # "mean" or "sum" over matched parameters
        ortho_weight: float = 0.0,         # coefficient for input/output orthogonality
        ortho_input_name: str = "input2h",
        ortho_output_name: str = "readout_layer",
        mse_reduce: str = "per_trial",     # "per_trial" (default) or "global"
        activity_reduce: str = "per_trial", # "per_trial" (default) or "global"
    )
```

Combines the supervised task loss with optional L2 activity, L2 weight, and input/output orthogonality penalties. Safe to use with models that do not expose the requested weight attributes (the orthogonality term returns 0).

The `*_reduce` options let the objective match reference-notebook conventions:
- `mse_reduce="global"` computes a single masked MSE over the whole batch (used in the latent-circuit and flexible-multitask notebooks).
- `activity_reduce="global"` ignores the loss mask and regularizes global mean firing rate (used in the same notebooks).
- `weight_reduce="sum"` applies the coefficient to the raw sum of squared weights (used in the flexible-multitask notebook).

#### `ReconstructionObjective` (Paradigm B — unified reconstruction)

Registered name: `"reconstruction"`. Fits a student model to recorded teacher
data held by a `ReconstructionDataset`:

```
loss = behavior_weight * MSE(outputs, targets)
     + activity_weight * ACT_LOSS(map(states), activity)
```

```python
class ReconstructionObjective(Objective):
    def __init__(
        self,
        behavior_weight: float = 1.0,   # 0 disables the behavior term
                                        # (batch need not contain "targets")
        activity_weight: float = 1.0,   # 0 disables the activity term
        state_map: str = "auto",        # "auto" | "identity" | "embedding"
        activity_fn: str | Callable | None = None,
        recorded_dims: Sequence[int] | torch.Tensor | None = None,
        activity_loss: str = "nmse",    # "nmse" | "mse"
        eps: float = 1e-8,              # NMSE denominator clamp
    )
```

- `state_map`: how student states are mapped into the teacher activity space.
  `"identity"` when both live in the same space (LINT trajectory fitting,
  connectome teacher/student with matched units); `"embedding"` lifts student
  latents via `model.embedding_matrix` (latent circuit, Langdon & Engel 2025);
  `"auto"` picks `"embedding"` when the model exposes `embedding_matrix`, else
  `"identity"`.
- `activity_fn`: optional transform applied to student states BEFORE the state
  map — `None` (use states), `"firing_rates"` (`model.get_firing_rates`), or
  callable `(model, states) -> Tensor`.
- `recorded_dims`: indices selecting a subset of activity dimensions, applied
  to BOTH sides after the state map (partial recording, e.g. only M of N
  units observed).
- `activity_loss="nmse"`: mean-centered teacher, clamped denominator. With
  `state_map="embedding"` and default weights this objective is numerically
  identical to the former `LatentCircuitObjective`.

Batch keys: `"inputs"` and `"activity"` required; `"targets"` required when
`behavior_weight > 0`; `"mask"` optional. Logs contain `"loss"` plus `"mse_z"`
(behavior term) and `"nmse_y"` / `"mse_y"` (activity term).

#### `TeacherForcingObjective` (Paradigm B)

```python
class TeacherForcingObjective(Objective):
    def __init__(self, alpha: float = 0.1, forcing_interval: int | None = None):
        """alpha: forcing strength (1.0 = pure teacher forcing, 0.0 = free running).
        DSR typically uses small alpha (e.g. 0.1) for sparse forcing on chaotic systems.
        Supports alpha annealing via Trainer's forcing schedule."""

def generalized_teacher_forcing(z_pred, z_obs, alpha) -> Tensor:
    """z = alpha * z_obs + (1-alpha) * z_pred"""
```

#### `BehavioralObjective` (Tiny RNN)

```python
class BehavioralObjective(SupervisedObjective):
    def __init__(self, task_type: str = "classification",
                 l1_weight: float | None = None):
        """Next-action NLL for behavioral fitting. Standard batch:
        {"inputs": (B,T,input_dim), "targets": (B,T), "mask": (B,T)|None}

        Thin compatibility subclass of SupervisedObjective (classification):
        the masked cross-entropy loss and the output_h0 alignment (leading
        output step dropped when outputs are T+1 long, matching the original
        tinyRNN scores[:-1]) come from the base class; this subclass adds the
        tinyRNN-style L1 penalty on recurrent weights and the "nll" log entry.

        l1_weight: explicit coefficient; None (default) reads
        model.config.l1_weight, 0 disables. The penalty is applied via
        model.get_l1_loss() when the model provides it (gated_rnn family).

        Logs: {"loss", "acc", "nll", ["l1"]}.
        """
```


#### `ConstrainedSupervisedObjective` (Paradigm A with structural regularizer)

```python
class ConstrainedSupervisedObjective(SupervisedObjective):
    def __init__(self, task_type: str = "classification", constraint_weight: float = 0.0):
        """Adds constraint_weight * model.constraint_loss() to the supervised loss."""
```

### Loss Functions and Metrics

**Primary module**: `neuralrnn.train.losses`

Reusable loss functions, regularizers, and metrics. All loss functions accept either raw `torch.Tensor` or `DynamicsModelOutput` (which delegates arithmetic ops to `.outputs`).

#### Loss terms

```python
def masked_mse(output, target, mask=None, reduction="per_trial") -> Tensor:
    """Masked mean squared error.
    reduction: "per_trial" (mean MSE across trials) or "global" (total SE / total mask).
    """

def masked_cross_entropy(logits, targets, mask=None) -> Tensor:
    """Masked cross-entropy for (B,T,C) logits and (B,T) targets."""

def masked_nll(logits, targets, mask=None) -> Tensor:
    """Alias for masked_cross_entropy."""
```

`loss_mse` is retained as an alias for `masked_mse`.

#### Regularizers

```python
def activity_l2(states, mask=None, reduction="per_trial") -> Tensor:
    """Mean squared activity E[h^2].
    reduction: "per_trial" (masked mean per trial, then mean over trials)
               or "global" (ignore mask, mean over all elements).
    """

def weight_l2(model, patterns=None, reduction="mean") -> Tensor:
    """Squared L2 over matched parameters.
    reduction: "mean" (mean squared value) or "sum" (raw sum of squares).
    """

def weight_l1(model, patterns=None) -> Tensor:
    """Mean L1 over matched parameters."""

def orthogonality_penalty(input_weight, output_weight, normalize_columns=True) -> Tensor:
    """||B^T B - diag(B^T B)||_2 with B = normalize([W_in | W_out^T])."""

def model_orthogonality_penalty(model, input_name="input2h", output_name="readout_layer") -> Tensor:
    """Convenience wrapper; returns 0 if attributes are missing."""
```

#### Metrics

```python
def accuracy_classification(logits, targets, mask=None) -> Tensor:
    """Standard argmax accuracy, optionally masked."""

def accuracy_general(output, targets, mask) -> Tensor:
    """Sign-based accuracy for binary decision tasks."""
```

**Usage**:

```python
from neuralrnn.train.losses import masked_mse, activity_l2, accuracy_classification

loss = masked_mse(model_output, y_val, mask_val)
reg = activity_l2(states, mask_val)
acc = accuracy_classification(model_output, targets_val, mask_val)
```

#### `TDObjective` (critic-only TD learning)

**Module**: `neuralrnn.train.objectives.td` — registered name `"td"`.

TD(0) semi-gradient value learning for critic-only value models (any core with a
scalar readout; the model's `forward` output is taken as `V_t`):

    loss = masked MSE( V_t ,  r_{t+1} + gamma * V_{t+1}.detach() )

The TD target uses `targets` as the reward stream; masking requires both `t` and
`t+1` valid. Works with the generic `Trainer` — use `keep_best=True` to restore
best-loss weights (reference: Qian & Burrell 2024 value-RNN, gamma = 0.83).

```python
obj = TDObjective(gamma=0.83)
loss, logs = obj.compute_loss(model, batch)   # logs: {"loss", "mean_value"}
```

### Cross-Validation

**Module**: `neuralrnn.train.cv`

For behavioral fitting (Tiny RNN style). Nested CV with configuration grid search.

```python
def config_combination(base_config: dict, config_ranges: dict) -> list[dict]:
    """Cartesian product: base_config x config_ranges.
    Each result gets a "model_name" field from the varied keys."""

@dataclass
class CVResult:
    config: dict
    outer_val_losses: list[float]
    @property
    def mean_val_loss(self) -> float: ...

def behavior_cv_training(base_config: dict, config_ranges: dict,
                         fit_one_fn, n_samples: int) -> list[CVResult]:
    """Nested CV: outer splits for generalization, inner splits for model selection.
    fit_one_fn(config, train_idx, val_idx, seed) -> val_loss"""

def find_best_models_for_exp(results: list[CVResult]) -> CVResult:
    """Select the config with lowest mean validation loss."""
```

---

## 8. Analysis Layer

All analysis tools depend **only** on the `NeuralDynamicsModel` interface (`recurrence`/`readout`/`jacobian`/`generate`). They never import specific model classes. This is the key to making interpretability analysis model-agnostic.

### Fixed Points

**Module**: `neuralrnn.analysis.fixed_points`

```python
@dataclass
class FixedPoint:
    z: np.ndarray                       # Coordinates (M,)
    speed: float                        # ||F(z) - z|| (numeric); 0 (analytic)
    eigenvalues: np.ndarray | None      # Jacobian eigenvalues
    is_stable: bool | None              # Discrete: max|eig| < 1
    order: int = 1                      # 1 = fixed point; k > 1 = k-cycle
    cycle: np.ndarray | None            # k-cycle points (order, M)

@dataclass
class FixedPointSet:
    points: list[FixedPoint]
    def coords(self) -> np.ndarray: ... # Stack all z's
    def __len__(self) -> int: ...
    def __iter__(self): ...
```

#### `NumericFixedPointFinder`

```python
class NumericFixedPointFinder:
    def __init__(
        self,
        n_candidates: int = 64,     # Number of initial candidate states
        n_iters: int = 10000,       # Adam optimization iterations
        lr: float = 1e-3,           # Learning rate
        speed_tol: float = 1e-5,    # Speed threshold for acceptance
        dedup_tol: float = 1e-2,    # Deduplication radius
        init_scale: float = 3.0,    # Random init scale
        init_positive: bool = True, # Init in positive orthant
    ) -> None: ...

    def find(self, model: NeuralDynamicsModel, *,
             task_input: Tensor | None = None,
             init_states: Tensor | None = None) -> FixedPointSet:
        """Minimize ||F(z) - z||^2 with Adam from multiple initial points.
        task_input: (input_dim,) fixed input condition for the search."""
```

#### `AnalyticPLRNNFixedPointFinder`

```python
class AnalyticPLRNNFixedPointFinder:
    def __init__(self, max_order: int = 1, outer_it: int = 300,
                 inner_it: int = 100) -> None: ...

    def find(self, model: NeuralDynamicsModel, *,
             task_input: Tensor | None = None) -> FixedPointSet:
        """Exact enumeration of fixed points and k-cycles using PLRNN's
        piecewise-linear structure. Requires model.supports_analytic_fixed_points.
        Constant task_input is folded into the effective bias before solving."""
```

#### `ScipyFixedPointFinder`

Ported from trainRNNbrain's `DynamicSystemAnalyzer`. Uses scipy's `fsolve` (exact root-finding) or `minimize(method='Powell')` (approximate). More robust for stiff systems than the gradient-based numeric backend.

```python
class ScipyFixedPointFinder:
    def __init__(
        self,
        n_candidates: int = 100,     # Number of initial candidate points
        mode: str = "exact",         # "exact" (fsolve) or "approx" (Powell)
        fun_tol: float = 1e-12,      # Function value tolerance
        sigma_init_guess: float = 0.01,  # Gaussian noise for init guesses
        diff_cutoff: float = 1e-7,   # Deduplication L2 distance
        seed: int = 42,
    ) -> None: ...

    def find(self, model: NeuralDynamicsModel, *,
             task_input: Tensor | None = None,
             init_states: Tensor | None = None) -> FixedPointSet:
        """Find fixed points using scipy root-finding.
        mode="exact" uses fsolve (Levenberg-Marquardt); mode="approx" uses Powell."""
```

#### Unified Entry

```python
def find_fixed_points(model: NeuralDynamicsModel, *, backend: str = "auto",
                      task_input: Tensor | None = None,
                      max_order: int = 1, **kwargs) -> FixedPointSet:
    """Auto-select backend: analytic (if supported) else numeric.
    backend: "auto" / "numeric" / "analytic" / "scipy".
    task_input: constant external input condition. For the analytic backend it is
                folded into the effective bias (e.g. h1 + C*s); for numeric/scipy
                it is held fixed during the search.
    max_order: highest cycle order for the analytic backend."""
```

### Linearization

**Module**: `neuralrnn.analysis.linearization`

```python
@dataclass
class LinearizationResult:
    jacobian: np.ndarray            # (M, M)
    eigenvalues: np.ndarray         # (M,) complex
    eigenvectors: np.ndarray        # (M, M) complex
    is_stable: bool                 # max|eig| < 1
    n_unstable: int                 # Count of |eig| >= 1

def linearize(model: NeuralDynamicsModel, z, *,
              task_input: Tensor | None = None) -> LinearizationResult:
    """Linearize model at state z. z: (M,) tensor or ndarray."""

def dominant_direction(lin: LinearizationResult) -> np.ndarray:
    """Real part of the eigenvector for the largest eigenvalue."""

def classify_fixed_point(lin: LinearizationResult) -> str:
    """Returns "stable", "unstable", or "saddle(k)" where k is the number of unstable directions."""
```

### Vector Field

**Module**: `neuralrnn.analysis.vector_field`

```python
@dataclass
class VectorField:
    grid_pc: np.ndarray         # Grid points in plane coords (G, 2)
    velocity_pc: np.ndarray     # Velocity vectors projected to plane (G, 2)
    speed: np.ndarray           # ||F(z)-z|| full-dim norm (G,)

@torch.no_grad()
def compute_vector_field(
    model: NeuralDynamicsModel,
    basis: np.ndarray,          # (2, M) — two directions defining the plane
    mean: np.ndarray,           # (M,) — plane origin (data mean)
    *, task_input: Tensor | None = None,
    extent: tuple = (-3.0, 3.0),
    n_grid: int = 20,
) -> VectorField:
    """Sample F(z)-z on a 2D grid in the plane spanned by basis, centered at mean.
    Returns data for quiver plots."""
```

### Dimensionality Reduction

**Module**: `neuralrnn.analysis.dimensionality`

```python
@dataclass
class PCAResult:
    components: np.ndarray              # (n_components, M)
    mean: np.ndarray                    # (M,)
    explained_variance_ratio: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project (..., M) -> (..., n_components)"""
    def inverse_transform(self, Y: np.ndarray) -> np.ndarray:
        """Back-project (..., n_components) -> (..., M)"""

def fit_pca(X: np.ndarray, n_components: int = 2) -> PCAResult:
    """PCA via SVD (no sklearn dependency). X: (N, M)."""

def effective_dimensionality(
    X: np.ndarray,
    variance_threshold: float = 0.95,
) -> int:
    """Number of PCs needed to explain `variance_threshold` fraction of variance."""

@torch.no_grad()
def collect_states(model: NeuralDynamicsModel, dataset,
                   n_batches: int = 1) -> np.ndarray:
    """Run model on dataset batches, flatten to (N_points, M) for PCA/analysis."""
```

### Sequentiality Analysis

**Module**: `neuralrnn.analysis.sequentiality`

Tools for quantifying and visualizing neural sequences in task-trained RNNs. The Sequentiality Index and peak-time sorting follow Orhan & Ma (2019); the same helpers are reused for the Zhou et al. (2023) T+WM ramp-to-sequence analysis in example 15. `split_ei_weight_submatrices` is provided as a general E/I submatrix utility.

```python
def compute_sequentiality_index(
    states: np.ndarray,
    threshold: float = 0.1,
    window: int = 5,
    n_bins: int = 20,
) -> float:
    """Orhan & Ma Sequentiality Index.
    states: (N_trials, T, M) or (N_points, M).
    Returns mean SI across trials."""

def sort_neurons_by_peak_time(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (peak_times, sort_idx) for each unit."""

def weight_profile_by_peak_order(
    weight: np.ndarray,
    peak_times: np.ndarray,
    max_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean/sd recurrent weights as a function of peak-time order difference."""

def split_ei_weight_submatrices(
    weight: np.ndarray,
    ei_mask: Sequence[int] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Split recurrent weight matrix into EE/EI/IE/II submatrices."""
```


### Lyapunov Exponent

**Module**: `neuralrnn.analysis.lyapunov`

```python
@torch.no_grad()
def max_lyapunov_exponent(
    model: NeuralDynamicsModel,
    z1: Tensor,                 # (M,) initial condition
    T: int = 10000,             # Steps for exponent computation
    T_trans: int = 1000,        # Transient steps to discard
    ons: int = 1,               # QR re-orthogonalization period
    dt: float | None = None,    # Sampling interval: divide result by dt for continuous-time exponent
) -> float:
    """Compute the maximal Lyapunov exponent via QR iteration on Jacobians.
    lambda_max > 0 indicates chaos. For discrete-time maps trained on data sampled
    at interval dt (e.g. Lorenz-63 with dt=0.01), pass dt to obtain the continuous-time
    exponent comparable to the ODE literature (Lorenz63 ≈ 0.906)."""
```

### DSR Metrics (D_stsp, D_H)

**Module**: `neuralrnn.analysis.stsp_metrics`

```python
def state_space_divergence(x_gen, x_true, method="auto", **kwargs) -> float:
    """D_stsp: state space distribution divergence.
    Auto-selects: binning (dim <= 4) else GMM Monte Carlo.
    x_*: (T, N) arrays. Lower is better."""

def state_space_divergence_binning(x_gen, x_true, n_bins=30) -> float:
    """D_stsp via histogram + Laplace smoothing + KL. Best for low-dim (≤4)."""

def state_space_divergence_gmm(x_gen, x_true, scaling=1.0,
                                max_used=10000, mc_n=1000) -> float:
    """D_stsp via GMM Monte Carlo KL. More stable for high-dim."""

def power_spectrum_error(X, X_gen, smoothing=20.0) -> float:
    """D_H: per-dimension Hellinger distance of smoothed power spectra.
    Captures temporal structure fidelity. X, X_gen: (T, N)."""

def hellinger_distance(p, q) -> float:
    """Hellinger distance between two distributions (arrays)."""
```

### Demixed PCA and Axis Alignment

**Module**: `neuralrnn.analysis.demixed`

Marginalization-based demixed PCA (Kobak et al. 2016, eLife 5:e10989;
official code: https://github.com/wielandbrendel/dPCA, reference copy at
`reference_project/analysis/dPCA`) for trial-aligned RNN
states, plus the axis-alignment utilities used by Kleinman et al. (2025) to
relate representational axes to inter-area weight structure. Pure numpy;
consumes arrays and the per-trial condition dicts from the data layer.
Centering is per neuron across trials and time (as in the official package);
axes come from the SVD of each marginalized condition-mean matrix (a
simplification of the official regularized encoder/decoder optimization —
equivalent when trial noise is ignored, as for RNN trajectories).

```python
def fit_dpca(states, conditions, variables=("direction", "color"), n_axes=1) -> DPCAResult:
    """states: (n_trials, T, M). conditions: per-trial dicts containing every
    key in `variables` (filter out catch trials beforehand). Returns unit axes
    and trial-count-weighted variance fractions per marginalization
    ("condition_independent", each variable, all interactions)."""

@dataclass
class DPCAResult:
    axes: dict[str, np.ndarray]         # marginalization -> (n_axes, M)
    variance_ratio: dict[str, float]    # marginalization -> variance fraction
    def transform(self, states, marginalization: str) -> np.ndarray: ...

def axis_overlap_matrix(axes_a, axes_b) -> np.ndarray:
    """Dot products between unit axis sets (partial orthogonalization, Fig. 4b)."""

def axis_svd_alignment(axis, W, n_random=100, seed=0) -> dict:
    """|cos| of an axis with each right singular vector of W (e.g. W21) plus a
    random-vector baseline (Fig. 4f)."""

def potent_null_projection(axis, W, rank: int) -> dict:
    """Squared-norm fractions of an axis in the top-`rank` potent space vs the
    null space of W (Fig. 4c)."""
```

### Line Attractor Analysis

**Module**: `neuralrnn.analysis.line_attractor`

Analyzes line attractors — continuous slow manifolds where the network state drifts very slowly (‖RHS‖ ≈ 0), supporting stable maintenance of continuous variables.

```python
@dataclass
class LineAttractorPoint:
    z: np.ndarray                       # State-space coordinate (M,)
    speed: float                        # ‖F(z) - z‖
    distance: float                     # Cumulative distance along LA
    eigenvalues: np.ndarray | None      # Jacobian eigenvalues
    jacobian: np.ndarray | None         # Jacobian matrix

@dataclass
class LineAttractorResult:
    points: list[LineAttractorPoint]
    endpoints: tuple[np.ndarray, np.ndarray]  # (left, right)
    projection_axes: np.ndarray | None        # (3, M) for 3D viz

def find_line_attractor_endpoints(model, *, context_input, n_steps=1000,
                                   relax_steps=10, initial_state=None):
    """Find left/right endpoints by running with nudged inputs."""

def walk_line_attractor(model, *, context_input, endpoint_left, endpoint_right,
                        n_points=31, max_iter=100):
    """Walk along line attractor, minimizing ‖RHS‖² at each point.
    Uses scipy.optimize.minimize with SLSQP."""

def compute_line_attractor(model, *, context_input, projection_axes=None,
                           n_steps=1000, n_points=31) -> LineAttractorResult:
    """Unified entry: find endpoints → walk → compute analytics."""
```


### PLRNN Invariant Manifolds

**Module**: `neuralrnn.analysis.manifolds`

DetectingManifolds-style tracing of stable/unstable manifolds for PLRNN-family models (shallow, dend, ALRNN). Works on the effective shallowPLRNN parameters returned by `model.analytic_parameters(task_input)`.

```python
@dataclass
class ManifoldSegment:
    points: np.ndarray           # (n_points, M) support points
    center: np.ndarray           # (M,) anchor point
    basis: np.ndarray            # (manifold_dim, M) orthonormal basis
    eigenvalues: np.ndarray      # (manifold_dim,) local eigenvalues
    region_id: int | None = None
    is_stable: bool = True

@dataclass
class ManifoldTrace:
    segments: list[ManifoldSegment]
    fixed_point: np.ndarray | None = None
    is_stable: bool = True

class PLRNNManifoldTracer:
    def __init__(self, max_iter=10, n_samples=500, factor=0.1,
                 propagation_steps=100, variance_threshold=0.95, seed=None): ...

    def trace(self, A, W1, W2, h1, h2, z0, stable=True) -> ManifoldTrace: ...

def compute_manifold(model, fixed_point: np.ndarray,
                     task_input: Tensor | None = None,
                     stable: bool = True, **tracer_kwargs) -> ManifoldTrace:
    """Trace stable/unstable manifold of a PLRNN fixed point under constant task input."""
```

### Linear Algebra Utilities

**Module**: `neuralrnn.analysis.linalg_utils`

Model-agnostic linear algebra and trajectory utilities. All functions operate on numpy arrays or torch tensors — no dependency on specific model classes.

| Function | Description |
|----------|-------------|
| `phi_prime(x)` | tanh derivative: `1 - tanh²(x)`, used in gain analysis |
| `gram_schmidt(vecs)` | Classical Gram-Schmidt orthogonalization (numpy) |
| `gram_schmidt_pt(mat)` | Row-wise Gram-Schmidt orthogonalization (torch, in-place) |
| `gram_factorization(G)` | Factorize Gramian/covariance matrix into basis vectors |
| `overlap_matrix(vecs)` | Pairwise inner-product overlap matrix of vectors |
| `corrvecs(v, w)` | Cosine similarity between two vectors |
| `project(v, subspace_vecs)` | Project vector onto a subspace |
| `angle_vectors(v, w)` | Angle between two vectors (radians) |
| `angle_vec_subsp(v, vecs)` | Angle between vector and subspace (radians) |
| `flatten_trajectory(X)` | Reshape `(trials, time, dim)` → `(trials*time, dim)` |
| `unflatten_trajectory(X_flat, n_trials)` | Reverse of `flatten_trajectory` |
| `map_device(tensors, net)` | Move tensor(s) to same device as a network |

### Population Structure Analysis

**Module**: `neuralrnn.analysis.population_structure`

Tools for extracting connectivity vectors and performing Gaussian mixture clustering on neuron feature spaces. Uses duck-typing on model attributes (`m`, `n`, `wi`, `wo`, `rank`, `input_size`, `output_size`).

#### `make_vecs`

```python
def make_vecs(net) -> list[np.ndarray]:
    """Extract connectivity vectors from a low-rank-like network.

    Returns 2R + K + O vectors (each length N):
      - R from columns of m, R from columns of n,
      - K from rows of wi, O from columns of wo.

    Args:
        net: Model with attributes m (N,R), n (N,R), wi (K,N),
             wo (N,O), rank, input_size, output_size.

    Returns:
        list of (N,) numpy arrays
    """
```

#### `gmm_fit`

```python
def gmm_fit(neurons_fs, n_components, algo='bayes', n_init=50,
            random_state=None) -> tuple[np.ndarray, object]:
    """Fit a GMM to neuron feature vectors.

    Args:
        neurons_fs: list of (N,) arrays or (d, N) feature matrix
        n_components: number of clusters
        algo: 'em' (GaussianMixture) or 'bayes' (BayesianGaussianMixture)
        n_init: number of EM initializations
        random_state: seed

    Returns:
        labels: (N,) int array of cluster assignments
        model: fitted sklearn mixture model
    """
```

#### `compute_population_means` / `compute_population_covariances`

```python
def compute_population_means(X, labels) -> np.ndarray:
    """(n_pops, d) mean feature vector per population."""

def compute_population_covariances(X, labels) -> list[np.ndarray]:
    """List of (d, d) covariance matrices per population."""
```

### CCA Alignment Across Views

**Module**: `neuralrnn.analysis.cca`.

Aligns hidden-unit activity recorded under several *views* (conditions,
sessions, days) into one common latent space: z-score → per-view PCA at a
variance threshold → multi-view regularized CCA (SUMCORR) on the PCA
loadings, whose rows (units) are matched across views. Units must be matched
across views (e.g. the same RNN probed under different conditions); time
axes need not match. For two views the canonical correlations match
`sklearn.cross_decomposition.CCA` (verified to ~2e-5); use this module for
the full PCA pipeline, `n_views >= 3`, or a reusable projector for held-out
activity.

```python
cca = fit_cca(activities, var_threshold=0.95, n_components=3, reg=0.0)
#   activities: list of (T_i, H) activity matrices, one per view
V = cca.transform(Z, view=i)       # (T, n_components) canonical projection
pca_loadings(Z, var_threshold)     # z-score + PCA step alone
multiset_cca(views, n_components, reg)   # SUMCORR CCA alone
```

---

## 9. Visualization

**Module**: `neuralrnn.visualization`

Comprehensive plotting utilities for dynamical systems analysis. All functions accept **data** (numpy arrays, dataclasses), not models — visualization is decoupled from analysis. All functions accept an optional `ax` parameter for composition and return `(fig, ax)`.

### Trajectory Plots

```python
def plot_trajectories_2d(trajectories, pca_result=None, *,
                         colors=None, labels=None, ax=None,
                         alpha=0.5, linewidth=0.5, show_legend=True):
    """Plot multiple trajectories projected to 2D PCA plane.
    trajectories: list of (T_i, M) arrays. Each gets its own color/label."""

def plot_trajectories_3d(trajectories, pca_result=None, *,
                         colors=None, labels=None, ax=None,
                         alpha=0.5, linewidth=0.5, elev=25, azim=45):
    """Plot trajectories in 3D PCA space.
    elev/azim: camera angles for 3D rotation control."""
```

### Fixed Point Plots

```python
def plot_fixed_points(fixed_points, pca_result=None, *,
                      ax=None, colors=None, markers=None, size=80):
    """Plot fixed points on 2D PCA plane with stability coloring.
    stable=blue circle, unstable=red X, saddle=orange triangle."""

def plot_fixed_points_3d(fixed_points, pca_result=None, *,
                         ax=None, colors=None, elev=25, azim=45):
    """Plot fixed points in 3D PCA space."""
```

### Vector Field

```python
def plot_vector_field(vector_field, *, ax=None, color='gray',
                      scale=None, width=0.003, alpha=0.7,
                      speed_colormap='YlOrRd', show_speed=False):
    """Quiver plot of vector field on 2D plane.
    show_speed=True: color-encodes speed magnitude."""
```

### Combined Phase Portrait

```python
def plot_phase_portrait(trajectories=None, fixed_points=None,
                        vector_field=None, pca_result=None, *,
                        colors=None, labels=None, title=None, figsize=(8, 6)):
    """Combined: trajectories + fixed points + vector field on single 2D plot."""
```

### Weight Matrices

```python
def plot_weight_matrix(W, *, title=None, ax=None, cmap='RdBu_r',
                       center_zero=True, colorbar=True):
    """Heatmap of a weight matrix (W_inp, W_rec, W_out)."""

def plot_connectivity(W_inp, W_rec, W_out, *, dale_mask=None,
                      sort=True, figsize=(15, 4)):
    """Side-by-side heatmaps of input/recurrent/output weight matrices.
    If dale_mask given, sorts neurons by E/I identity."""
```

### Line Attractor Plots

```python
def plot_line_attractor(la_result, pca_result=None, *,
                        ax=None, show_rhs=True, color='#2196F3'):
    """Plot line attractor in 2D PCA space with optional |RHS|² color coding."""

def plot_line_attractor_3d(la_result, projection_axes, *,
                           ax=None, trajectories=None, elev=25, azim=45):
    """Plot line attractor in 3D subspace (e.g. choice/context/sensory).
    projection_axes: (3, M) defining the 3D subspace."""
```

### Animation

```python
def animate_trajectories_3d(trajectories, pca_result=None, *,
                            colors=None, labels=None, fps=30,
                            duration=10.0, elev=25, step=2):
    """Create rotating 3D animation of trajectories (camera orbits z-axis).
    Returns matplotlib.animation.FuncAnimation."""

def animate_trajectory_progression(trajectories, pca_result=None, *,
                                   colors=None, labels=None, projection="3d",
                                   fps=30, n_frames=None, elev=25, azim=45,
                                   linewidth=1.0, alpha=0.8, trail_alpha=0.15):
    """Progressive trajectory drawing animation — reveals trajectories timestep
    by timestep, showing how RNN states evolve over time.
    projection: "2d" or "3d". Returns matplotlib.animation.FuncAnimation."""
```

### Other Plots

```python
def plot_averaged_responses(responses, dale_mask=None, *, ax=None,
                            cmap='RdBu_r', labels=None):
    """Heatmap of per-cluster averaged firing rate trajectories."""

def plot_psychometric_curves(curves, *, ax=None, colors=None):
    """Plot psychometric curves (coherence vs P(right))."""

def plot_trial_predictions(predictions, targets, *, mask=None,
                           n_trials=6, figsize=(12, 8)):
    """Plot multiple trials: predicted vs target output traces.
    Handles dimension mismatches: integer class labels (B, T) are auto-expanded
    to one-hot when predictions is (B, T, O) with O > 1."""
```
---

## 10. RL Layer

On-policy reinforcement learning for recurrent agents contains four pluggable pieces:

| piece | where | extension hook |
|---|---|---|
| envs | `neuralrnn.rl.envs` | `register_env(name, factory)` |
| agent | `neuralrnn.models.actor_critic` | any registered core via `ActorCriticConfig.core_config` |
| loss | `neuralrnn.rl.losses` | `@register_rl_loss(name)` |
| trainer | `neuralrnn.rl.trainer` | `RLTrainer(agent, envs, args, loss=..., post_step_hook=...)` |

Critic-only value learning (no policy, offline episodic data) does not need the
RL trainer: use `TDObjective` (Section 7, `"td"`) with the generic `Trainer`,
`ContingencyDataset` (Section 6, `"contingency"`) or any episodic dataset, and
`neuralrnn.rl.probe` (10.7) for value/RPE analyses.

### Environments

**Module**: `neuralrnn.rl.envs`

```python
def make_env(name: str, **kwargs) -> Callable[[], gym.Env]:
    """Return a thunk (gym-style factory). Registered names:
    "echochoice"          — ECHOICE economic-choice battery (Battista 2026 port)
    "plume"               — odor plume tracking (Singh 2023 port)
    "maze"                — toroidal maze foraging + think action (Jensen 2024 port)
    "neurogym:<Task>"     — wraps ngym.make(<Task>).unwrapped
    "gym:<id>"            — wraps gym.make(<id>) + RecordEpisodeStatistics"""

def register_env(name: str, factory: Callable[..., Callable]) -> None

ENV_REGISTRY: dict[str, Callable]

class SyncVectorEnv:
    """Synchronous vector env (list of thunks). Old/new gym API shims,
    auto-reset on termination with info["final_observation"]."""
    def __init__(self, thunks: list[Callable])
    def reset(self) -> np.ndarray                       # (N, obs_dim)
    def step(self, actions) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]
        # -> (obs, rewards, terms, truncs, infos); dones = terms | truncs

class VecNormalize:  # in neuralrnn.rl.vecnormalize (SB3 semantics)
    """Duck-typed wrapper around SyncVectorEnv: running obs normalization and
    reward scaling by the discounted-return std (both clipped, default ±10).
    Singh-2023 trains behind this (the reference's make_vec_envs applies SB3
    VecNormalize to all 1-D-obs envs); fresh stats per curriculum stage."""

class OnlineObsNorm:  # in neuralrnn.rl.vecnormalize
    """Single-env wrapper for EVAL: online-updating obs normalization,
    reproducing the reference's fresh training-mode VecNormalize around the
    eval env. Rewards/infos pass through raw. Transparent attribute access
    (incl. writes) to the wrapped env."""

class EchoiceEnv(gym.Env):  # in neuralrnn.rl.envs.echoice
    """Battista-2026 ECHOICE. 16-dim obs (rule one-hots 0-4, fixation flag 5,
    quantities/10 on 6-10, probabilities on 11-15), Discrete(4) actions
    (0=fixate, 1=A, 2=C(+B), 3=E(+D)), dt=20 ms.
    rules: 0 standard, 1 risky, 2 sequential, 3 ternary, 4 bundle.
    Keyword `rules=(...)` restricts the sampled task subset.
    Episode info (info["episode"]) includes: rule, r, n_dec, n_corr, rt,
    choice, t_fix, t_rule, t_go, na..ne, pa..pe, eva..eve, nc, ne, pc, pe, evc, eve."""

class NeurogymEnvAdapter:  # in neuralrnn.rl.envs.neurogym_env
    """Gymnasium-style adapter around a neurogym task (one env step = one dt).
    Neurogym TrialEnvs never return terminated; trial boundaries are signaled
    by info["new_trial"]. The adapter turns each trial into an episode: when
    new_trial fires it reports terminated=True and attaches
    info["episode"] = {"r", "l", "performance"?}, so SyncVectorEnv/RLTrainer
    reset the agent's hidden state at trial boundaries and log per-trial
    returns — no task-specific code needed.
    make_env("neurogym:PerceptualDecisionMaking-v0", dt=100, timing={...})."""

class PlumeEnv:  # in neuralrnn.rl.envs.plume (Singh 2023 port)
    """Odor plume tracking over a replayed precomputed plume (25 Hz snapshots).
    3-dim egocentric obs [wind_x, wind_y, odor]; continuous Box(2) action
    [move, turn] (squash (tanh(a)+1)/2 applied in-env when squash_action=True).
    Reward: tick -10/300 (+5x tick off-plume), +101 HOME (<=0.2 m), radial
    step shaping, OOB penalty; termination HOME / OOB (stray>2 m) / 300 steps.
    Curriculum kwargs: birthx/birthx_max (puff sparsity), qvar, diff_min/max
    (start distribution), flipping, odor_scaling; fixed_x/y/angle/time_offset +
    *_algo="fixed" for the evaluation grid. info["episode"] = {r, l, outcome}."""

class MazeEnv:  # in neuralrnn.rl.envs.maze (Jensen, Hennequin & Mattar 2024 port)
    """4x4 toroidal maze (recursive-backtracker walls + 3 extra openings) with
    a hidden reward location resampled every episode — a meta-learning MDP:
    maze knowledge lives in the weights, goal knowledge in the hidden state.
    Discrete(5) actions: 0-3 cardinal moves (1.0 time unit; bumping a wall
    stays put), 4 = think (planning_time=0.3, runs the bound WorldModelPlanner
    and writes its 33-dim feedback into the next observation). Episode budget
    50 time units; reaching the goal rewards 1 and teleports the agent to a
    random non-goal cell (next trial). 88-dim obs: one-hot prev action (0:5),
    prev reward (5), elapsed/budget (6), one-hot location (7:23), walls +x
    (23:39), walls +y (39:55), planning feedback (55:88; zeros when no
    rollout). Step info carries agent_loc, goal_loc, aux_targets (next-state,
    reward-location class indices for A2CPredLoss), walls, and "rollout" (the
    RolloutResult when a think action planned).
    generate_maze(arena_size, n_holes, rng) builds the (16, 4) wall array."""

# plume data layer: neuralrnn.rl.envs.plume_sim
PLUME_DATASETS                    # constantx5b5 / noisy3x5b5 / switchNNx5b5 ...
plume = load_or_generate_plume(name, data_dir)   # cached numpy sim (25 Hz)
plume.puffs_at(k)  # -> (x, y, radius, puff_id); plume.wind_at(k)
# deterministic plume centerline (port of the reference centerline_cli.py):
plume.has_centerline
cx, cy, ca = plume.centerline_at(k)         # polyline + angles at snapshot k
ang = plume.centerline_angle_at(k, x)       # median tangent within half_width
```

### Agent: `ActorCriticModel`

**Module**: `neuralrnn.models.actor_critic` (registered as `"actor_critic"`)

```python
class ActorCriticConfig(NeuralRNNConfig):
    model_type = "actor_critic"
    core_config: dict            # dict with "model_type" of ANY registered RNN core
    action_dim: int
    action_type: str = "discrete"        # "discrete" | "continuous" | "none" (critic-only)
    policy_logit_scale: float = 1.0      # inverse policy temperature on logits
    log_std_init: float = 0.0            # continuous only: state-independent log_std init
    head_hidden_dims: tuple = ()         # hidden layers for BOTH heads; () = plain Linear
    head_activation: str = "tanh"        # head hidden activation
    head_init: str = "uniform"           # "uniform" (|U(0,1)|*scale/sqrt) | "orthogonal"
                                         #   (hidden gain sqrt(2), actor-out 0.01, critic-out 1.0)
    readout_e_only: bool = True          # heads read E units only (E-I cores)
    actor_positive: bool = False         # clamp head weights >= 0 (project_constraints)
    critic_positive: bool = False
    core_input_positive: bool = False    # clamp core input weights >= 0
    head_init_scale: float = 0.4         # |U(0,1)| * scale / sqrt(M_read) init
    value_bias: bool = True
    # auxiliary prediction head (e.g. Jensen-2024 world model); 0 = disabled
    aux_head_out_dim: int = 0            # output size of the aux head
    aux_head_hidden_dims: tuple = ()     # hidden layers of the aux head
    aux_head_activation: str = "relu"
    aux_input: str = "state_action"      # "state_action" = [h, onehot(a)]
                                         #   (discrete only) | "state" = h
    aux_slices: dict | None = None       # {name: (start, stop)} named logit
                                         # slices (planners / sliced CE losses)

class ActorCriticModel(NeuralDynamicsModel):
    """Wraps a registered core (self.core) with actor/critic heads.
    action_type="continuous": diagonal Gaussian policy (actor head mean +
    learned state-independent log_std; any action squashing happens in the
    ENVIRONMENT, so log-probs need no Jacobian correction). readout(z) returns
    scaled logits (discrete) or the action mean (continuous).
    Delegates recurrence/readout to the core, so all analysis tools work."""
    def step(self, x_t, z_prev, done=None): ...
        # -> (action, log_prob, entropy, value, z_next); done (B,) resets state
        # action: (B,) long (discrete) or (B, action_dim) float (continuous)
    def get_value(self, x_t, z_prev): ...
    def value(self, z): ...              # V(z) from a hidden state (B, M) -> (B,)
    def policy_mode(self, z): ...        # deterministic action (argmax / mean)
    def evaluate_sequence(self, inputs, z0, dones, actions): ...
        # batch-first BPTT replay -> (logps, entropies, values, states, z_T)
        # return_aux=True also returns aux logits (B, T, D) for aux losses
    def aux_logits(self, z, actions): ...  # aux head output from hidden states
        # (B, M) + action indices (B,) -> (B, D); needs aux_head_out_dim > 0
    def project_constraints(self): ...
        # in-place abs() on actor/critic/core.input weights per config flags
```

### Returns, buffer, loss

**Module**: `neuralrnn.rl.returns`

```python
class NStepReturns:  def compute(self, rewards, values, dones, next_value, gamma): ...  # (T,N) -> returns
class GAE(gae_lambda=0.95):  # same interface -> (advantages, returns)
def build_return_estimator("nstep" | "gae", gae_lambda=0.95)
```

**Module**: `neuralrnn.rl.buffers`

```python
class RecurrentRolloutBuffer(num_steps, num_envs, obs_shape, device="cpu"):
    """Time-first (T, N, ...) rollout storage incl. chunk-initial state z_init."""
    def add(self, step, obs, action, logprob, reward, done, value, z_init): ...
    def compute_returns(self, estimator, next_value, next_done, gamma): ...
    def iterate_minibatches(self, num_minibatches, rng): ...
        # env-axis slices -> batch-first dicts (nB, T, ...) for evaluate_sequence
```

**Module**: `neuralrnn.rl.losses`

All RL losses share one call signature so any of them drops into `RLTrainer`
unchanged:

```python
loss, logs = loss_fn(new_logp, old_logp, advantages, new_values, old_values,
                     returns, entropies, states=None)
# all tensor args (B, T) except states (B, T, M), only used when activity_l2 > 0
# logs keys: pg_loss, v_loss, entropy, approx_kl, old_approx_kl, clipfrac, activity_l2

@register_rl_loss("ppo")
class PPOLoss:
    """CleanRL clipped surrogate. Defaults match Battista 2026:
    clip_coef=0.1, vf_coef=0.5, ent_coef=0.01, clip_vloss=False,
    norm_adv=False, activity_l2=0.0"""

@register_rl_loss("reinforce")
class ReinforceLoss:
    """REINFORCE with a learned value baseline (Song, Yang & Wang 2017):
    pg = -(advantages * new_logp).mean(), value MSE, optional entropy bonus.
    old_logp/old_values ignored (no ratio, no clipping) — train strictly
    on-policy with RLTrainingArguments(update_epochs=1, num_minibatches=1,
    estimator="nstep"). Defaults: vf_coef=0.5, ent_coef=0.0, norm_adv=False,
    activity_l2=0.0. approx_kl/old_approx_kl/clipfrac log as 0."""

def build_rl_loss(name: str = "ppo", **kwargs)
def register_rl_loss(name: str)          # class decorator
RL_LOSS_REGISTRY: dict
```

Losses that need extra rollout signals declare `requires_aux = True` and take
an additional `extras` keyword (`RLTrainer` wires it automatically):

```python
@register_rl_loss("a2c_pred")
class A2CPredLoss:
    """Jensen, Hennequin & Mattar (2024): REINFORCE with value baseline +
    entropy bonus (gradient-equivalent to the paper's uniform-prior KL
    regularizer) + cross-entropy on the agent's auxiliary (world-model) head:
        loss = pg_coef*(-mean(A*logp)) + vf_coef*0.5*mean((V-R)^2)
               - ent_coef*mean(H) + pred_coef*mean_s CE(aux[s], target_s)
    extras provides aux_logits (B, T, D) — from evaluate_sequence(...,
    return_aux=True) — and aux_targets (B, T, K) per-step class indices
    collected by the trainer from info["aux_targets"] (column order follows
    aux_slices insertion order). Requires the agent's aux head
    (aux_head_out_dim > 0) and RLTrainingArguments(aux_target_dim=K).
    Paper coefficients: pg_coef=1.0, vf_coef=0.05, ent_coef=0.05,
    pred_coef=0.5; aux_slices default {"next_state": (0,16),
    "reward": (17,33)}. Use with update_epochs=1, num_minibatches=1,
    gamma=1.0, estimator="nstep" (strictly on-policy A2C)."""
```

### Trainer

**Module**: `neuralrnn.rl.trainer`

```python
@dataclass
class RLTrainingArguments:
    total_timesteps: int = 1_000_000
    num_envs: int = 32
    num_steps: int = 128              # rollout length per env (batch = num_envs*num_steps)
    estimator: str = "nstep"          # "nstep" | "gae"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_epochs: int = 4
    num_minibatches: int = 4          # env-axis slices
    lr: float = 2.5e-4
    anneal_lr: bool = False
    adv_norm: str = "none"            # "none" | "rollout" (normalize advantages
                                      # over the whole rollout before the epoch
                                      # loop — the ikostrikov-PPO convention used
                                      # e.g. by Singh-2023; per-minibatch norm is
                                      # PPOLoss(norm_adv=True) instead)
    adam_eps: float = 1e-5
    weight_decay: float = 1e-6
    max_grad_norm: float = 1.0
    seed: int = 0
    device: str = "cpu"               # CPU recommended for small recurrent agents
    output_dir: str | None = None
    eval_every: int | None = None     # updates between eval_fn calls
    save_every: int | None = None
    early_stop_metric: str | None = None
    early_stop_threshold: float | None = None
    progress_bar: bool = True
    aux_target_dim: int = 0           # >0: collect per-step info["aux_targets"]
                                      # (K class indices) into the buffer and
                                      # pass them to losses with requires_aux
    reset_at_update_start: bool = False  # reset all envs at each update start,
                                      # so rollouts are episode-aligned
                                      # (Jensen-2024 protocol)

class RLTrainer:
    def __init__(self, agent, envs, args, loss=None, eval_fn=None, post_step_hook=None):
        """loss defaults to PPOLoss(); post_step_hook(agent) runs after each
        optimizer step (default: agent.project_constraints() if present)."""
    def train(self) -> dict: ...
        # -> {"scalars": ..., "eval": [...]}; writes rl_training_args.json,
        #    eval_history.json, history.json, training_curves.png, checkpoints
        #    (save_every -> update_NNNN/, metric improvements -> best/, end -> final/)
```

### Rollout utilities

**Module**: `neuralrnn.rl.rollout`

```python
def collect_episodes(agent, envs, n_episodes, deterministic=False, device="cpu",
                     progress=False, keep_step_infos=False,
                     obs_transform=None) -> list[dict]:
    """Run evaluation episodes. Each dict: obs, states, actions, rewards,
    values (np arrays) + info (terminal info["episode"]).
    keep_step_infos=True also records step_infos (list of T per-step env info
    dicts — required for planner/replay analyses). obs_transform is applied
    to the observation BEFORE the agent sees it (e.g. zeroing the
    plan-feedback slice for ablations); the recorded obs stays original."""
```
