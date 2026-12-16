from __future__ import annotations

import copy
import math
from typing import Any

import torch
from rsl_rl.models.cnn_model import CNNModel
from rsl_rl.models.rnn_model import RNNModel
from rsl_rl.modules import RNN, HiddenState
from tensordict import TensorDict
from torch import nn


# class for CNN encoding, passed thru RNN, fed 1D into MLP
class CNNRNNModel(CNNModel):
  is_recurrent: bool = True

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    cnn_cfg: dict[str, dict] | dict[str, Any] | None = None,
    cnns: nn.ModuleDict | dict[str, nn.Module] | None = None,
    rnn_type: str = "lstm",
    rnn_hidden_dim: int = 256,
    rnn_num_layers: int = 1,
  ) -> None:
    self.latent_dim = rnn_hidden_dim

    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims,
      activation,
      obs_normalization,
      distribution_cfg,
      cnn_cfg,
      cnns,
    )

    # self.obs_dim (1D groups) and self.cnn_latent_dim (CNN output) are set above
    self.rnn = RNN(
      self.obs_dim + self.cnn_latent_dim, rnn_hidden_dim, rnn_num_layers, rnn_type
    )

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    """CNN+1D latent (CNNModel), then through the RNN."""
    latent = super().get_latent(obs)
    latent = self.rnn(latent, masks, hidden_state).squeeze(0)
    return latent

  def reset(
    self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None
  ) -> None:
    self.rnn.reset(dones, hidden_state)

  def get_hidden_state(self) -> HiddenState:
    return self.rnn.hidden_state  # type: ignore

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    self.rnn.detach_hidden_state(dones)

  def _get_latent_dim(self) -> int:
    """Return the latent dimensionality consumed by the MLP head."""
    return self.latent_dim

  def as_jit(self) -> nn.Module:
    """Return a version of the model compatible with Torch JIT export."""
    if isinstance(self.rnn.rnn, nn.LSTM):
      return _TorchCNNLSTMModel(self)
    elif isinstance(self.rnn.rnn, nn.GRU):
      return _TorchCNNGRUModel(self)
    raise NotImplementedError(f"Unsupported RNN type: {type(self.rnn.rnn)}")

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    """Return a version of the model compatible with ONNX export."""
    return _OnnxCNNRNNModel(self, verbose)


class _TorchCNNGRUModel(nn.Module):
  """Exportable CNN+GRU model for JIT."""

  def __init__(self, model: CNNRNNModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.cnns = nn.ModuleList(
      [copy.deepcopy(model.cnns[g]) for g in model.obs_groups_2d]
    )
    self.rnn = copy.deepcopy(model.rnn.rnn)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self.rnn.cpu()
    self.register_buffer(
      "hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
    )

  def forward(self, obs_1d: torch.Tensor, obs_2d: list[torch.Tensor]) -> torch.Tensor:
    latent_1d = self.obs_normalizer(obs_1d)
    latent_cnn = torch.cat([cnn(x) for cnn, x in zip(self.cnns, obs_2d)], dim=-1)
    latent = torch.cat([latent_1d, latent_cnn], dim=-1)
    latent, h = self.rnn(latent.unsqueeze(0), self.hidden_state)
    self.hidden_state[:] = h  # type: ignore
    latent = latent.squeeze(0)
    out = self.mlp(latent)
    return self.deterministic_output(out)

  @torch.jit.export
  def reset(self) -> None:
    self.hidden_state[:] = 0.0  # type: ignore


class _TorchCNNLSTMModel(nn.Module):
  """Exportable CNN+LSTM model for JIT."""

  def __init__(self, model: CNNRNNModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.cnns = nn.ModuleList(
      [copy.deepcopy(model.cnns[g]) for g in model.obs_groups_2d]
    )
    self.rnn = copy.deepcopy(model.rnn.rnn)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self.register_buffer(
      "hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
    )
    self.register_buffer(
      "cell_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
    )

  def forward(self, obs_1d: torch.Tensor, obs_2d: list[torch.Tensor]) -> torch.Tensor:
    latent_1d = self.obs_normalizer(obs_1d)
    latent_cnn = torch.cat([cnn(x) for cnn, x in zip(self.cnns, obs_2d)], dim=-1)
    latent = torch.cat([latent_1d, latent_cnn], dim=-1)
    latent, (h, c) = self.rnn(latent.unsqueeze(0), (self.hidden_state, self.cell_state))
    self.hidden_state[:] = h  # type: ignore
    self.cell_state[:] = c  # type: ignore
    latent = latent.squeeze(0)
    out = self.mlp(latent)
    return self.deterministic_output(out)

  @torch.jit.export
  def reset(self) -> None:
    self.hidden_state[:] = 0.0  # type: ignore
    self.cell_state[:] = 0.0  # type: ignore


class _OnnxCNNRNNModel(nn.Module):
  is_recurrent: bool = True

  def __init__(self, model: CNNRNNModel, verbose: bool) -> None:
    super().__init__()
    self.verbose = verbose
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.cnns = nn.ModuleList(
      [copy.deepcopy(model.cnns[g]) for g in model.obs_groups_2d]
    )
    self.rnn = copy.deepcopy(model.rnn.rnn)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()

    if isinstance(self.rnn, nn.LSTM):
      self.rnn_type = "lstm"
    elif isinstance(self.rnn, nn.GRU):
      self.rnn_type = "gru"
    else:
      raise NotImplementedError(f"Unsupported RNN type: {type(self.rnn)}")

    self.obs_groups_2d = model.obs_groups_2d
    self.obs_dims_2d = model.obs_dims_2d
    self.obs_channels_2d = model.obs_channels_2d
    self.obs_dim_1d = model.obs_dim
    self.hidden_size = self.rnn.hidden_size
    self.num_layers = self.rnn.num_layers

  def forward(self, obs_1d: torch.Tensor, *rest: torch.Tensor):
    """rest = (*obs_2d, h_in[, c_in])."""
    n2d = len(self.obs_groups_2d)
    obs_2d = rest[:n2d]
    h_in = rest[n2d]
    c_in = rest[n2d + 1] if self.rnn_type == "lstm" else None

    latent_1d = self.obs_normalizer(obs_1d)
    latent_cnn = torch.cat([cnn(x) for cnn, x in zip(self.cnns, obs_2d)], dim=-1)
    latent = torch.cat([latent_1d, latent_cnn], dim=-1)

    if self.rnn_type == "lstm":
      x, (h, c) = self.rnn(latent.unsqueeze(0), (h_in, c_in))
    else:
      x, h = self.rnn(latent.unsqueeze(0), h_in)
      c = None

    x = x.squeeze(0)
    out = self.mlp(x)
    out = self.deterministic_output(out)
    if self.rnn_type == "lstm":
      return out, h, c
    return out, h

  def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
    dummy_1d = torch.zeros(1, self.obs_dim_1d)
    dummy_2d = []
    for i in range(len(self.obs_groups_2d)):
      h, w = self.obs_dims_2d[i]
      c = self.obs_channels_2d[i]
      dummy_2d.append(torch.zeros(1, c, h, w))
    h_in = torch.zeros(self.num_layers, 1, self.hidden_size)
    if self.rnn_type == "lstm":
      c_in = torch.zeros(self.num_layers, 1, self.hidden_size)
      return (dummy_1d, *dummy_2d, h_in, c_in)
    return (dummy_1d, *dummy_2d, h_in)

  @property
  def input_names(self) -> list[str]:
    names = ["obs", *self.obs_groups_2d, "h_in"]
    if self.rnn_type == "lstm":
      names.append("c_in")
    return names

  @property
  def output_names(self) -> list[str]:
    names = ["actions", "h_out"]
    if self.rnn_type == "lstm":
      names.append("c_out")
    return names


#######################
# DeFM frozen depth encoder
#######################
# pinned commit of github.com/leggedrobotics/defm, loaded through torch.hub
DEFM_HUB_REPO = "leggedrobotics/defm:4849a368d669ae5d34bcd612fa3620f0e8a7ab83"
_DEFM_MEAN = (0.248880, 0.495620, 0.492858)
_DEFM_STD = (0.139357, 0.271314, 0.297177)
_DEFM_MAX_DEPTH_C1 = 100.0
_DEFM_MAX_DEPTH_C2 = 9.0


class DeFMEncoder(nn.Module):
  """Frozen DeFM CNN backbone as a drop-in for rsl_rl's CNN."""

  output_channels = None

  def __init__(
    self, variant: str, cutoff_distance: float, stage: str = "pooled"
  ) -> None:
    """stage="pooled": LayerNorm'd global average of C5 (B, C).
    stage="c4_pool2": the network cut after its third stage, its raw stride-16
    C4 map 2x2 average-pooled (B, C, H/32, W/32); the pool is fixed, only to
    shrink the cached obs. Stage 4 is dropped, the kept weights are untouched.
    """
    super().__init__()
    assert stage in ("pooled", "c4_pool2"), stage
    self.cutoff_distance = cutoff_distance
    self.stage = stage
    self.backbone = torch.hub.load(
      DEFM_HUB_REPO, variant, pretrained=True, trust_repo=True, verbose=False
    )
    # only the backbone + pooled C5 is used; drop the BiFPN head
    del self.backbone.fpn
    del self.backbone.norm_patch
    if stage == "c4_pool2":
      self.backbone = _truncate_to_c4(self.backbone.backbone)
    for p in self.backbone.parameters():
      p.requires_grad_(False)
    self.backbone.eval()
    self.register_buffer("mean", torch.tensor(_DEFM_MEAN).view(1, 3, 1, 1))
    self.register_buffer("std", torch.tensor(_DEFM_STD).view(1, 3, 1, 1))
    with torch.no_grad():
      self.output_dim = int(self.forward(torch.ones(1, 1, 64, 64)).shape[1])

  def train(self, mode: bool = True) -> DeFMEncoder:
    super().train(mode)
    self.backbone.eval()
    return self

  def preprocess(self, x: torch.Tensor) -> torch.Tensor:
    """defm.utils.utils.convert_to_3channel_metric + Normalize, batched."""
    depth = torch.clamp(x * self.cutoff_distance, 0.0, _DEFM_MAX_DEPTH_C1)
    log_depth = torch.log1p(depth)
    c1 = log_depth / math.log1p(_DEFM_MAX_DEPTH_C1)
    c2 = torch.clamp(log_depth / math.log1p(_DEFM_MAX_DEPTH_C2), 0.0, 1.0)
    min_log = log_depth.amin(dim=(-2, -1), keepdim=True)
    max_log = log_depth.amax(dim=(-2, -1), keepdim=True)
    rng = max_log - min_log
    c3 = torch.where(
      rng > 0, (log_depth - min_log) / rng.clamp_min(1e-12), torch.zeros_like(log_depth)
    )
    return (torch.cat([c1, c2, c3], dim=1) - self.mean) / self.std

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
      if self.stage == "c4_pool2":
        return nn.functional.avg_pool2d(self.backbone(self.preprocess(x)), 2)
      return self.backbone.forward_no_bifpn(self.preprocess(x))["global_backbone"]


def _truncate_to_c4(extractor: nn.Module) -> nn.Module:
  """Cut DeFM's traced feature extractor (returns c3/c4/c5) after stage 3.

  Re-points the graph output at the c4 node and drops everything after it, so
  the result only holds the stem + stages 1-3 with their pretrained weights.
  """
  graph = copy.deepcopy(extractor.graph)
  out = next(n for n in graph.nodes if n.op == "output")
  out.args = (out.args[0]["c4"],)
  gm = torch.fx.GraphModule(extractor, graph)
  gm.graph.eliminate_dead_code()
  gm.recompile()
  gm.delete_all_unused_submodules()
  return gm


_DEFM_ENCODERS: dict[tuple[str, float, str, str], DeFMEncoder] = {}


def get_defm_encoder(
  variant: str,
  cutoff_distance: float,
  device: str | torch.device,
  stage: str = "pooled",
) -> DeFMEncoder:
  """One shared frozen encoder per (variant, cutoff, stage, device), for env obs."""
  key = (variant, cutoff_distance, stage, str(device))
  if key not in _DEFM_ENCODERS:
    _DEFM_ENCODERS[key] = DeFMEncoder(variant, cutoff_distance, stage).to(device).eval()
  return _DEFM_ENCODERS[key]


class DeFMFeatRNNModel(RNNModel):
  """RNN student over proprio + cached DeFM features.

  The env's camera obs group already holds the frozen DeFM feature
  (mdp.defm_features), so rollouts store features, not images, and the
  update never re-runs the backbone. For deployment the ONNX export puts the
  encoder back in front, so the policy still takes the raw depth image.

  cnn_cfg carries the DeFM settings (rsl_rl's RNNModel has no CNN):
  {"defm_variant": ..., "cutoff_distance": 2.0, "image_shape": (H, W),
   "feature_group": "camera"}
  """

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    cnn_cfg: dict[str, Any] | None = None,
    rnn_type: str = "lstm",
    rnn_hidden_dim: int = 256,
    rnn_num_layers: int = 1,
  ) -> None:
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims,
      activation,
      obs_normalization,
      distribution_cfg,
      rnn_type,
      rnn_hidden_dim,
      rnn_num_layers,
    )
    assert cnn_cfg is not None and "defm_variant" in cnn_cfg
    self.feature_group = cnn_cfg.get("feature_group", "camera")
    # the feature group must be last so [proprio, feature] splits cleanly
    assert self.obs_groups[-1] == self.feature_group, self.obs_groups
    self.image_shape = tuple(cnn_cfg["image_shape"])
    # export-only copy of the frozen encoder (training reads env features)
    self.export_encoder = DeFMEncoder(
      cnn_cfg["defm_variant"], cnn_cfg["cutoff_distance"]
    )
    self.feature_dim = obs[self.feature_group].shape[-1]
    assert self.feature_dim == self.export_encoder.output_dim

  def as_jit(self) -> nn.Module:
    raise NotImplementedError("DeFM students export to ONNX only")

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    return _OnnxDeFMFeatRNNModel(self, verbose)


class _OnnxDeFMFeatRNNModel(nn.Module):
  """ONNX: (obs, depth image, h, c) -> encoder -> normalizer -> LSTM -> MLP.

  Same inputs/outputs as _OnnxCNNRNNModel, so the deploy side only sees a
  bigger camera input.
  """

  is_recurrent: bool = True

  def __init__(self, model: DeFMFeatRNNModel, verbose: bool) -> None:
    super().__init__()
    self.verbose = verbose
    self.encoder = copy.deepcopy(model.export_encoder)
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.rnn = copy.deepcopy(model.rnn.rnn)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    assert isinstance(self.rnn, nn.LSTM), "DeFM students use an LSTM"
    self.feature_group = model.feature_group
    self.obs_dim_1d = model.obs_dim - model.feature_dim
    self.image_shape = model.image_shape
    self.hidden_size = self.rnn.hidden_size
    self.num_layers = self.rnn.num_layers

  def forward(
    self,
    obs_1d: torch.Tensor,
    image: torch.Tensor,
    h_in: torch.Tensor,
    c_in: torch.Tensor,
  ):
    feat = self.encoder(image)
    x = self.obs_normalizer(torch.cat([obs_1d, feat], dim=-1))
    x, (h, c) = self.rnn(x.unsqueeze(0), (h_in, c_in))
    out = self.deterministic_output(self.mlp(x.squeeze(0)))
    return out, h, c

  def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
    return (
      torch.zeros(1, self.obs_dim_1d),
      torch.ones(1, 1, *self.image_shape),
      torch.zeros(self.num_layers, 1, self.hidden_size),
      torch.zeros(self.num_layers, 1, self.hidden_size),
    )

  @property
  def input_names(self) -> list[str]:
    return ["obs", self.feature_group, "h_in", "c_in"]

  @property
  def output_names(self) -> list[str]:
    return ["actions", "h_out", "c_out"]


#######################
# DeFM cut after stage 3, spatial C4 map -> small trainable head -> LSTM
#######################
class DeFMSpatialHead(nn.Module):
  """Trainable reduction of the frozen C4 map, keeping its spatial layout.

  per-location LayerNorm over channels (as DeFM normalizes its dense features)
  -> 1x1 conv -> ELU -> flatten. For RegY400 at 128x224 the cached map is
  (208, 4, 7) -> (32, 4, 7) = 896, i.e. a 4x7 grid of 32-ch cells (student-9's
  CNN ends at a 2x4 grid of 32-ch cells).
  """

  output_channels = None

  def __init__(self, in_channels: int, in_hw: tuple[int, int], channels: int):
    super().__init__()
    self.norm = nn.LayerNorm(in_channels)
    self.conv = nn.Conv2d(in_channels, channels, kernel_size=1)
    self.act = nn.ELU()
    self.output_dim = channels * in_hw[0] * in_hw[1]

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    return self.act(self.conv(x)).flatten(1)


class DeFMSpatialRNNModel(CNNRNNModel):
  """CNN+LSTM student whose "CNN" is the trainable head over the cached C4 map.

  The env's camera group holds the frozen, stage-3-cut DeFM map
  (mdp.defm_features with defm_stage="c4_pool2"), so rollouts store maps and the
  update never runs the backbone. The ONNX export puts the cut encoder back in
  front of the head, so the deployed policy still takes the raw depth image.

  cnn_cfg carries the DeFM settings:
  {"defm_variant": ..., "cutoff_distance": 2.0, "image_shape": (H, W),
   "head_channels": 32, "feature_group": "camera"}
  """

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    cnn_cfg: dict[str, Any] | None = None,
    cnns: nn.ModuleDict | dict[str, nn.Module] | None = None,
    rnn_type: str = "lstm",
    rnn_hidden_dim: int = 256,
    rnn_num_layers: int = 1,
  ) -> None:
    assert cnn_cfg is not None and "defm_variant" in cnn_cfg
    feature_group = cnn_cfg.get("feature_group", "camera")
    _, c, h, w = obs[feature_group].shape
    if cnns is None:
      cnns = {
        feature_group: DeFMSpatialHead(c, (h, w), cnn_cfg.get("head_channels", 32))
      }
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims,
      activation,
      obs_normalization,
      distribution_cfg,
      None,
      cnns,
      rnn_type,
      rnn_hidden_dim,
      rnn_num_layers,
    )
    assert self.obs_groups_2d == [feature_group], self.obs_groups_2d
    self.feature_group = feature_group
    self.image_shape = tuple(cnn_cfg["image_shape"])
    # export-only copy of the frozen, cut encoder (training reads env maps)
    self.export_encoder = DeFMEncoder(
      cnn_cfg["defm_variant"], cnn_cfg["cutoff_distance"], stage="c4_pool2"
    )
    with torch.no_grad():
      fmap = self.export_encoder(torch.ones(1, 1, *self.image_shape))
    assert tuple(fmap.shape[1:]) == (c, h, w), (fmap.shape, (c, h, w))

  def as_jit(self) -> nn.Module:
    raise NotImplementedError("DeFM students export to ONNX only")

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    return _OnnxDeFMSpatialRNNModel(self, verbose)


class _OnnxDeFMSpatialRNNModel(_OnnxCNNRNNModel):
  """ONNX: (obs, depth image, h, c) -> cut DeFM -> head -> LSTM -> MLP.

  Same inputs/outputs as _OnnxCNNRNNModel, so the deploy side only sees a
  bigger camera input.
  """

  def __init__(self, model: DeFMSpatialRNNModel, verbose: bool) -> None:
    super().__init__(model, verbose)
    assert self.rnn_type == "lstm", "DeFM students use an LSTM"
    self.encoder = copy.deepcopy(model.export_encoder)
    self.image_shape = model.image_shape

  def forward(self, obs_1d: torch.Tensor, *rest: torch.Tensor):
    image, h_in, c_in = rest
    return super().forward(obs_1d, self.encoder(image), h_in, c_in)

  def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
    return (
      torch.zeros(1, self.obs_dim_1d),
      torch.ones(1, 1, *self.image_shape),
      torch.zeros(self.num_layers, 1, self.hidden_size),
      torch.zeros(self.num_layers, 1, self.hidden_size),
    )
