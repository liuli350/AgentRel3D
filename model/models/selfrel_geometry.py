"""Shared pretraining/SFT geometry path. No relative-coordinate targets or formulas."""
import torch
from torch import nn

SCHEMA = "selfrel_joint_reconstruction_pitch_v1"
SPEC = {"initialization": "random", "analytic_relation_targets": False,
        "input": "world_center_and_agent_xyz_yaw_pitch", "latent_dim": 7,
        "pose_dim": 7, "pitch_convention": "dataset_radians_no_sign_change",
        "group": "joint_yaw_and_xyz_translation"}


def position_scale(tensor):
    return tensor.new_tensor([10., 10., 5.])


def encode_pose(pos, yaw, pitch):
    return torch.cat((pos.float() / position_scale(pos),
                      yaw.float().cos()[:, None], yaw.float().sin()[:, None],
                      pitch.float().cos()[:, None], pitch.float().sin()[:, None]), -1)


class SelfRelationGeometry(nn.Module):
    """Raw world centers and raw agent pose -> unlabelled 7D relational bottleneck."""
    def __init__(self):
        super().__init__()
        self.loc_enc = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, 32), nn.GELU())
        self.pose_enc = nn.Sequential(nn.Linear(7, 128), nn.GELU(), nn.Linear(128, 32), nn.GELU())
        self.pose_to_loc_film = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 64))
        self.readout = nn.Linear(32, 7)

    def forward(self, centers, mask, pos, yaw, pitch):
        centers, pos, yaw = centers.float(), pos.float(), yaw.float().reshape(-1)
        loc = centers / position_scale(centers)
        loc = loc * mask[..., None].to(loc.dtype)
        lh = self.loc_enc(loc)
        ph = self.pose_enc(encode_pose(pos, yaw, pitch))[:, None, :]
        gamma, beta = self.pose_to_loc_film(ph).chunk(2, -1)
        code = (1 + gamma.tanh()) * lh + beta
        # No per-object unit normalization: that could erase useful magnitude.
        return self.readout(code) * mask[..., None].to(code.dtype)


class ConditionalReconstruction(nn.Module):
    """Only z and receiving agent pose are accessible; no center/scene skip path."""
    def __init__(self):
        super().__init__()
        # A learned pose-conditioned affine readout makes pose/code interaction
        # explicit without supplying an analytic inverse transform. Restricting
        # the decoder to be affine in z is an inductive bias, not a proof against
        # coordinate leakage; cross reconstruction/interventions remain needed.
        self.pose_to_decoder = nn.Sequential(nn.Linear(7, 128), nn.GELU(), nn.Linear(128, 128),
                                             nn.GELU(), nn.Linear(128, 24))

    def forward(self, z, pos, yaw, pitch):
        params = self.pose_to_decoder(encode_pose(pos, yaw, pitch))
        matrix, bias = params[:, :21].reshape(-1, 3, 7), params[:, 21:]
        return torch.einsum('bnk,bck->bnc', z, matrix) + bias[:, None, :]


def validate_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("schema") != SCHEMA or checkpoint.get("spec") != SPEC:
        raise ValueError("Expected random-initialized SelfRel self-supervision; GeoPre/Rel7 weights are not accepted")
    with torch.random.fork_rng(devices=[]):
        expected = SelfRelationGeometry().state_dict()
    actual = checkpoint.get("model", {})
    expected = {"selfrel_geometry." + k: v for k, v in expected.items()}
    if set(actual) != set(expected):
        raise ValueError("Incomplete/extra geometry or retained readout tensors")
    for k, value in actual.items():
        if value.shape != expected[k].shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid SelfRel tensor: {k}")
    if not checkpoint.get("selection", {}).get("fixed_validation_objective", False):
        raise ValueError("Missing fixed-objective selection metadata")
    print(f"Validated SelfRel epoch={checkpoint['epoch']}: {len(actual)} encoder+readout tensors; no analytic relation labels", flush=True)
    return checkpoint
