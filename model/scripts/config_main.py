"""Configuration for joint fine-tuning with SelfRel-a2o."""

def __path(variable, default):
    from os import environ
    from pathlib import Path

    return str(Path(environ.get(variable, default)).expanduser().resolve())


def __asset_path(variable, relative):
    from os import environ
    from pathlib import Path

    root = Path(environ.get("AGENTREL3D_ASSET_ROOT", "..")).expanduser().resolve()
    return __path(variable, root / relative)


def __task_files(split, chat_files):
    from pathlib import Path

    feature_dir = Path(__asset_path("SCENE_FEATURE_DIR", "annotations/CLASP-CF"))
    chat_dir = Path(__asset_path(f"CHATSCENE_{split.upper()}_DIR", f"datasets/chat-scenepp/{split}"))
    esqa_dir = Path(__asset_path("ESQA_ROOT", "datasets/esqa_pose_field"))
    features = [
        str(feature_dir / "scannet_clasp_cf_feats.pt"),
        str(feature_dir / "scannet_clasp_cf_videofeats.pt"),
        str(feature_dir / f"scannet_clasp_cf_{split}.pt"),
    ]
    tasks = {tag: [*features, str(chat_dir / name)] for tag, name in chat_files.items()}
    tasks.update({
        tag: [*features, str(esqa_dir / tag / f"{tag}_sqa_format_{split}_ego.json")]
        for tag in __esqa_tasks
    })
    return tasks

__esqa_tasks = ['action_consequence',
 'object_size',
 'passability',
 'placement',
 'reachability',
 'relative_angle',
 'relative_position',
 'size_comparison',
 'speed',
 'understand_position',
 'understand_rotation']

__chat_train_files = {'scanrefer': 'scanrefer_train.json',
 'scanrefer_cot': 'scanrefer_cot_train.json',
 'multi3dref': 'multi3dref_train.json',
 'scan2cap': 'scan2cap_train.json',
 'scanqa_cot': 'scanqa_cot_train.json',
 'obj_align': 'obj_align_train.json',
 'nr3d_caption': 'nr3d_caption_train.json',
 'scannet_caption': 'scannet_caption_train.json',
 'scannet_region_caption': 'scannet_region_caption_train.json',
 'scanqa': 'scanqa_train.json',
 'sqa3d': 'sqa3d_train.json'}

train_file_dict = __task_files('train', __chat_train_files)
train_tag = '#'.join(train_file_dict)

__chat_val_files = {'scanrefer': 'scanrefer_val.json',
 'multi3dref': 'multi3dref_val.json',
 'scan2cap': 'scan2cap_val.json',
 'scanqa': 'scanqa_val.json',
 'sqa3d': 'sqa3d_val.json'}

val_file_dict = __task_files('val', __chat_val_files)
val_tag = '#'.join(val_file_dict)

model = {'input_dim': 256,
 'img_input_dim': 1024,
 'pos_dim': 128,
 'system_path': 'prompts/system.txt',
 'instruction_path': 'prompts/instruction.txt',
 'max_txt_len': 192,
 'end_sym': '</s>',
 'role': ('USER', 'ASSISTANT'),
 'add_img_token': True,
 'use_lora': True,
 'train_emb': True,
 'train_img_proj': True,
 'max_obj_num': 400,
 'max_seq_len': 2048,
 'use_self_relation': True,
 'freeze_geom_mixer': True,
 'num_beams': 5,
 'attn_implementation': 'flash_attention_2'}

model["llama_model_path"] = __asset_path("VICUNA_PATH", "annotations/checkpoints/vicuna-7b-v1.5")
model["selfrel_whitening_path"] = __asset_path(
    "A2O_WHITENING", "model_weights/a2o/whitening_pca3.pth"
)
pretrained_path = __asset_path("STAGE1_CHECKPOINT", "annotations/checkpoints/ckpt_01_3446.pth")
warmup_path = __asset_path("A2O_WEIGHTS", "model_weights/a2o/a2o_cf400_best108.pth")

lora = {'lora_target_modules': ['q_proj',
                         'v_proj',
                         'k_proj',
                         'o_proj',
                         'gate_proj',
                         'up_proj',
                         'down_proj'],
 'lora_r': 16,
 'lora_alpha': 16,
 'lora_dropout': 0.05}

optimizer = {'opt': 'adamW',
 'lr': 0.00016,
 'opt_betas': [0.9, 0.999],
 'weight_decay': 0.02,
 'scaler_enable': False,
 'max_grad_norm': 0.01}

scheduler = {'sched': 'cosine', 'epochs': 3, 'min_lr_multi': 0.01, 'warmup_epochs': 0.1}

gpu_num = 4
batch_size = 1
accumulate_grad_batches = 32
num_workers = 2
eval_batch_size = 1
eval_num_workers = 0
device = 'cuda'
dist_url = 'env://'
evaluate = False
eval_checkpoint = None
sft_checkpoint = __asset_path("SFT_CHECKPOINT", "model_weights/agentrel3d_esqa_sft.pth")
annotation_root = __asset_path("ANNOTATION_ROOT", "annotations")
eval_auto_batch = False
resume = False
auto_resume = False
do_save = True
save_latest = False
debug = False
log_freq = 20
seed = 42
img_projector_path = ''

wandb = dict(enable=False, entity=None, project='SelfRel')
output_dir = __path("OUTPUT_DIR", "outputs/train")
