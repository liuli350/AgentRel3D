"""Remove DistributedSampler padding only; keep distinct original annotation rows."""
def merge_eval_predictions(predictions, expected_rows):
    unique={}
    for p in predictions:
        key=p['sample_id']
        if key not in unique:unique[key]=p
    if len(unique)!=expected_rows:
        raise ValueError(f'Evaluation coverage mismatch: {len(unique)} unique rows, expected {expected_rows}')
    return sorted(unique.values(),key=lambda p:(p['scene_id'],p['gt_id'],str(p['qid']),p['sample_id']))
