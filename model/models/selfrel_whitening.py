"""Frozen train-only PCA whitening. No semantic relation targets or learned probe."""
import hashlib
import torch
from torch import nn

SCHEMA = 'selfrel_pitch_cf400_retrain_pca3_whitening_v1'


def geometry_digest(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().float().contiguous()
        digest.update(key.encode()); digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def load_whitening(path, geometry_state=None):
    artifact = torch.load(path, map_location='cpu')
    if artifact.get('schema') != SCHEMA or artifact.get('fit_split') != 'train':
        raise ValueError('Expected train-only SelfRel PCA whitening artifact')
    if artifact.get('rank') != 3 or artifact.get('analytic_targets_used') is not False:
        raise ValueError('Invalid whitening rank/provenance')
    if artifact.get('num_queries') != 400:
        raise ValueError('Expected whitening fitted on the 400-query scene features')
    if artifact.get('source_checkpoint_schema') != 'selfrel_joint_reconstruction_pitch_v1':
        raise ValueError('Expected whitening fitted on a pitch-aware geometry checkpoint')
    state = artifact.get('state', {})
    if set(state) != {'mean', 'matrix'}:
        raise ValueError('Whitening requires exactly mean and matrix')
    for key, shape in [('mean', (7,)), ('matrix', (7, 7))]:
        if tuple(state[key].shape) != shape or not torch.isfinite(state[key]).all():
            raise ValueError('Invalid whitening tensor '+key)
    if torch.count_nonzero(state['matrix'][:, 3:]) != 0:
        raise ValueError('Near-zero variance directions must not be amplified')
    if torch.linalg.matrix_rank(state['matrix'].double()) != 3:
        raise ValueError('Whitening matrix must have rank three')
    if geometry_state is not None and artifact.get('geometry_digest') != geometry_digest(geometry_state):
        raise ValueError('Whitening was fitted on a different geometry checkpoint')
    return artifact


class FrozenSelfRelWhitening(nn.Module):
    def __init__(self, path):
        super().__init__()
        artifact = load_whitening(path)
        self.geometry_digest = artifact['geometry_digest']
        self.register_buffer('mean', artifact['state']['mean'].float())
        self.register_buffer('matrix', artifact['state']['matrix'].float())

    def forward(self, z):
        # A fixed global affine map, NOT per-object unit-length normalization.
        # Retains relative magnitudes and avoids autocast cancellation in PCA.
        with torch.autocast(device_type=z.device.type, enabled=False):
            return (z.float()-self.mean.float())@self.matrix.float()
