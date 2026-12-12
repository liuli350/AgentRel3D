import logging
import os
import random
from torch.utils.data import Dataset
import torch
import glob
from torch.nn.utils.rnn import pad_sequence
import re

logger = logging.getLogger(__name__)


def scene_id_from_feature_key(feature_key):
    """Preserve scene names; remove only the final numeric query id."""
    scene, separator, query = feature_key.rpartition('_')
    if not separator or not query.isdigit():
        raise ValueError(f"Invalid feature key: {feature_key!r}")
    return scene


def extract_agent_pose(item):
    """Read numeric agent pose in radians from pose_field or older annotations."""
    if not isinstance(item, dict):
        return [0.0, 0.0, 0.0], 0.0, 0.0, 0
    pose = item.get("pose_field")
    if isinstance(pose, dict):
        pos = pose["xyz"]
        if len(pos) != 3:
            raise ValueError("pose_field.xyz must have three coordinates")
        return [float(x) for x in pos], float(pose["yaw"]), float(pose["pitch"]), 1
    ag = item.get("agent")
    if isinstance(ag, dict):
        pos = ag.get("center")
        if pos is None:
            pos = ag.get("pos", [0.0, 0.0, 0.0])
        pos = [float(x) for x in pos[:3]]
        yaw = float(ag.get("yaw", 0.0))
        pitch = float(ag.get("pitch", 0.0))
        return pos, yaw, pitch, 1
    if "agent_center" in item:
        pos = [float(x) for x in item["agent_center"][:3]]
    else:
        pos = [float(x) for x in item.get("agent_floor_position", [0.0, 0.0, 0.0])[:3]]
    yaw = float(item.get("agent_yaw", 0.0))
    pitch = float(item.get("agent_pitch", 0.0))
    has = int("agent_yaw" in item and ("agent_floor_position" in item or "agent_center" in item))
    return pos, yaw, pitch, has

class BaseDataset(Dataset):

    def __init__(self, model_config):
        self.media_type = "point_cloud"
        self.anno = None
        self.attributes = None
        self.feats = None
        self.img_feats = None
        self.scene_feats = None
        self.scene_img_feats = None
        self.scene_masks = None
        self.feat_dim = model_config.input_dim
        self.img_feat_dim = model_config.img_input_dim
        self.max_obj_num = model_config.max_obj_num

    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
    
    def prepare_scene_features(self):
        if self.feats is not None:
            scan_ids = set(scene_id_from_feature_key(x) for x in self.feats.keys())
        else:
            scan_ids = set(scene_id_from_feature_key(x) for x in self.img_feats.keys())
        scene_feats = {}
        scene_img_feats = {}
        scene_masks = {}
        unwanted_words = ["wall", "ceiling", "floor", "object", "item"]
        for scan_id in scan_ids:
            if scan_id not in self.attributes:
                continue
            scene_attr = self.attributes[scan_id]
            # obj_num = scene_attr['locs'].shape[0]
            obj_num = self.max_obj_num
            obj_ids = scene_attr['obj_ids'] if 'obj_ids' in scene_attr else [_ for _ in range(obj_num)]
            if len(scene_attr['locs']) != obj_num or len(obj_ids) != obj_num:
                raise ValueError(f"{scan_id}: locs/query IDs must contain all {obj_num} queries")
            if [int(i) for i in obj_ids] != list(range(obj_num)):
                raise ValueError(f"{scan_id}: expected scene query IDs in index order")
            obj_labels = scene_attr['objects'] if 'objects' in scene_attr else [''] * obj_num
            # Padded query slots are excluded by the validity mask.
            valid_queries = (int(scene_attr['num_valid']) if 'num_valid' in scene_attr
                             else len(scene_attr['locs']))
            if not 0 < valid_queries <= len(scene_attr['locs']) <= obj_num:
                raise ValueError(
                    f"{scan_id}: invalid native query layout "
                    f"({valid_queries} valid of {len(scene_attr['locs'])} rows, max {obj_num})"
                )
            scene_feat = []
            scene_img_feat = []
            scene_mask = []
            for _i, _id in enumerate(obj_ids):
                item_id = '_'.join([scan_id, f'{_id:02}'])
                if self.feats is not None and item_id not in self.feats:
                    raise KeyError(f"Missing native 3D query feature: {item_id}")
                if self.feats is None or item_id not in self.feats:
                    # scene_feat.append(torch.randn((self.feat_dim)))
                    scene_feat.append(torch.zeros(self.feat_dim))
                else:
                    scene_feat.append(self.feats[item_id])
                if self.img_feats is None or item_id not in self.img_feats:
                    # scene_img_feat.append(torch.randn((self.img_feat_dim)))
                    scene_img_feat.append(torch.zeros(self.img_feat_dim))
                else:
                    scene_img_feat.append(self.img_feats[item_id].float())
                # if scene_feat[-1] is None or any(x in obj_labels[_id] for x in unwanted_words):
                #     scene_mask.append(0)
                # else:
                scene_mask.append(1 if _i < valid_queries else 0)
            scene_feat = torch.stack(scene_feat, dim=0)
            scene_img_feat = torch.stack(scene_img_feat, dim=0)
            scene_mask = torch.tensor(scene_mask, dtype=torch.int)
            scene_feats[scan_id] = scene_feat
            scene_img_feats[scan_id] = scene_img_feat
            scene_masks[scan_id] = scene_mask
        return scene_feats, scene_img_feats, scene_masks

    def get_anno(self, index):
        scene_id = self.anno[index]["scene_id"]
        if self.attributes is not None:
            scene_attr = self.attributes[scene_id]
            # obj_num = scene_attr["locs"].shape[0]
            scene_locs = scene_attr["locs"]
        else:
            scene_locs = torch.randn((1, 6))
        scene_feat = self.scene_feats[scene_id]
        if scene_feat.ndim == 1:
            scene_feat = scene_feat.unsqueeze(0)
        scene_img_feat = self.scene_img_feats[scene_id] if self.scene_img_feats is not None else torch.zeros((scene_feat.shape[0], self.img_feat_dim))
        scene_mask = self.scene_masks[scene_id] if self.scene_masks is not None else torch.ones(scene_feat.shape[0], dtype=torch.int)
        if not (
            len(scene_locs) == len(scene_feat) == len(scene_img_feat) == len(scene_mask) == self.max_obj_num
        ):
            raise ValueError(f"{scene_id}: inconsistent native query layout")
        # assigned_ids = torch.randperm(self.max_obj_num)[:len(scene_locs)]
        # assigned_ids = torch.randperm(len(scene_locs))
        assigned_ids = torch.randperm(self.max_obj_num) # !!!
        return scene_id, scene_feat, scene_img_feat, scene_mask, scene_locs, assigned_ids
    

def update_caption(caption, assigned_ids):
    new_ids = {int(assigned_id): i for i, assigned_id in enumerate(assigned_ids)}
    id_format = "<OBJ\\d{3}>"
    for match in re.finditer(id_format, caption):
        idx = match.start()
        old_id = int(caption[idx+4:idx+7])
        new_id = int(new_ids[old_id])
        caption = caption[:idx+4] + f"{new_id:03}" + caption[idx+7:]
    return caption


def recover_caption(caption, assigned_ids):
    id_format = "<OBJ\\d{3}>"
    for match in re.finditer(id_format, caption):
        idx = match.start()
        new_id = int(caption[idx+4:idx+7])
        try:
            old_id = int(assigned_ids[new_id])
        except:
            old_id = random.randint(0, len(assigned_ids)-1)
        caption = caption[:idx+4] + f"{old_id:03}" + caption[idx+7:]
    return caption


if __name__ == "__main__":
    caption = "<OBJ001> <OBJ002>"
    assigned_ids = torch.randperm(5)
    print(assigned_ids)
    caption = update_caption(caption, assigned_ids)
    print(caption)
    caption = recover_caption(caption, assigned_ids)
    print(caption)
