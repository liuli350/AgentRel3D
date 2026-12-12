"""Apply pose-conditioned FiLM using a frozen geometry encoder and train-only PCA."""
import torch
from torch import nn
from models.selfrel_geometry import SelfRelationGeometry, SCHEMA, SPEC
from models.selfrel_whitening import FrozenSelfRelWhitening, geometry_digest


def configure_a2o(model, config):
    model.use_self_relation = bool(getattr(config.model, 'use_self_relation', False))
    if not model.use_self_relation:
        return
    if not getattr(config.model, 'freeze_geom_mixer', True):
        raise ValueError('Main experiment requires frozen pretrained a2o')
    model.selfrel_geometry = SelfRelationGeometry().requires_grad_(False)
    warm = torch.load(config.warmup_path, map_location='cpu')
    if warm.get('schema') != SCHEMA or warm.get('spec') != SPEC:
        raise ValueError('Not a pitch-aware self-supervised 7D checkpoint')
    expected = {'selfrel_geometry.'+k for k in model.selfrel_geometry.state_dict()}
    if set(warm['model']) != expected:
        raise ValueError('Geometry checkpoint has missing/extra encoder weights')
    model.selfrel_geometry.load_state_dict({k.removeprefix('selfrel_geometry.'):v for k,v in warm['model'].items()})
    model.selfrel_whitening = FrozenSelfRelWhitening(config.model.selfrel_whitening_path)
    if geometry_digest(warm['model']) != model.selfrel_whitening.geometry_digest:
        raise ValueError('Whitening/geometry mismatch')
    # Same 7 -> hidden -> 2*hidden FiLM MLP used in the existing a2o models.
    model.agent_rel_film = nn.Sequential(nn.Linear(7,model.llama_dim), nn.GELU(), nn.Linear(model.llama_dim,2*model.llama_dim))


def apply_a2o(model, object_embed, image_embed, locs, mask, pos, yaw, pitch, has_pose):
    if not model.use_self_relation:
        return object_embed, image_embed
    if any(x is None for x in (pos,yaw,pitch,has_pose)):
        raise ValueError('a2o main batches require explicit pose fields and validity mask')
    with torch.no_grad():
        cond = model.selfrel_geometry(locs[...,:3],mask.bool(),pos,yaw,pitch.reshape(-1))
        cond = model.selfrel_whitening(cond)
    gamma,beta=model.agent_rel_film(cond).chunk(2,-1)
    valid=(mask.bool() & has_pose.bool().reshape(-1,1))[...,None].to(gamma.dtype)
    gamma=(1+gamma.tanh()*valid).to(object_embed.dtype)
    beta=(beta*valid).to(object_embed.dtype)
    # Mask AFTER the MLP: a zero code alone would still allow bias leakage.
    return gamma*object_embed+beta, None if image_embed is None else gamma*image_embed+beta
