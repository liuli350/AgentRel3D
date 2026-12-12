"""Self-supervised A2O objective and common-frame augmentations."""
import math

import torch
from torch import nn
from models.selfrel_geometry import position_scale

WEIGHTS = {"reconstruction": 1.0, "invariance": 1.0, "variance": 0.02,
           "mean": 0.001, "covariance": 0.001}


def joint_transform(centers, pos, yaw, angle, shift):
    """One common world-frame yaw rotation + translation; not an ego transform."""
    c, s = angle.cos(), angle.sin()
    def transform(points):
        cc, ss, tt = (c[:, None], s[:, None], shift[:, None, :]) if points.ndim == 3 else (c, s, shift)
        x, y, z = points.unbind(-1)
        return torch.stack((cc*x - ss*y, ss*x + cc*y, z), -1) + tt
    return transform(centers), transform(pos), yaw + angle


def random_views(batch, device, generator, training):
    centers, mask, pos, yaw = [x.to(device) for x in batch]
    b = len(pos)
    def rand(shape):
        return torch.rand(shape, generator=generator, device=device)
    if training:
        # Independently resample the physical agent pose, so pose cannot become
        # a sample identifier. Each scene still contains many different objects.
        choose = rand((b,)) < .5
        pos = pos + (rand((b, 3))*2 - 1) * pos.new_tensor([2., 2., .5]) * choose[:, None]
        yaw = torch.where(choose, (rand((b,))*2 - 1)*math.pi, yaw)
    # Both views use independent world coordinate systems, including the first
    # view: a decoder cannot memorize canonical scene coordinates as a shortcut.
    views = []
    for _ in range(2):
        angle = (rand((b,))*2 - 1)*math.pi
        shift = (rand((b, 3))*2 - 1)*pos.new_tensor([5., 5., 1.5])
        views.append(joint_transform(centers, pos, yaw, angle, shift))
    return mask, views


def masked_mean(error, mask):
    return (error.mean(-1) * mask).sum() / mask.sum().clamp_min(1)


def latent_regularizers(z1, z2, mask):
    flat = torch.cat((z1[mask], z2[mask]), 0)
    mean = flat.mean(0)
    centered = flat - mean
    std = (centered.square().mean(0) + 1e-4).sqrt()
    # Across-sample scale control, not per-vector normalization. Magnitudes of
    # individual relations remain available to the downstream FiLM.
    variance = (nn.functional.relu(.25 - std) + nn.functional.relu(std - 2.)).mean()
    covariance = centered.T @ centered / max(len(flat)-1, 1)
    offdiag = covariance - covariance.diag().diag()
    return variance, mean.square().mean(), offdiag.square().sum() / 42, std


def save(out, name, checkpoint):
    temporary = out / (name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(out / name)


def collate(samples):
    x,p,y,q=(torch.stack([r[i] for r in samples]) for i in range(4))
    return x,torch.ones(x.shape[:2],dtype=torch.bool),p,y,q


def views(batch,device,generator,training):
    mask,v=random_views(batch[:4],device,generator,training)
    # Common world yaw/translation leaves pitch unchanged; no roll or fabricated pitch.
    pitch=batch[4].to(device)
    return mask,[(*r,pitch) for r in v]


def objective(g,d,mask,v,ramp=1.):
    (x1,p1,y1,q1),(x2,p2,y2,q2)=v
    z1,z2=g(x1,mask,p1,y1,q1),g(x2,mask,p2,y2,q2)
    pred=(d(z1,p1,y1,q1),d(z2,p2,y2,q2),d(z1,p2,y2,q2),d(z2,p1,y1,q1))
    targets=(x1/position_scale(x1),x2/position_scale(x2),x2/position_scale(x2),x1/position_scale(x1))
    rec=sum(masked_mean(nn.functional.smooth_l1_loss(a,b,reduction='none'),mask) for a,b in zip(pred,targets))/4
    var,mean,cov,std=latent_regularizers(z1,z2,mask)
    parts={'reconstruction':rec,'invariance':masked_mean((z1-z2).square(),mask),'variance':var,'mean':mean,'covariance':cov}
    total=sum(v*WEIGHTS[k]*(ramp if k=='invariance' else 1.) for k,v in parts.items())
    return total,parts,(z1,z2,pred,targets)
