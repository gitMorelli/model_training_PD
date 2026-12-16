import time
import torch
import torchvision.transforms as T
import os
import pandas as pd
import time
import numpy as np
import json
import gc

from src.utils.training_utils import load_config
from src.utils.image_processing import get_transforms,get_mu_std
from src.utils.models import get_model
from src.utils.data_loading import prepare_loaders_PD, prepare_exclusion_sets_PD
from src.utils.data_loading import return_file_paths, load_grid_dict
from src.utils.training_utils import set_automatic_hyperparameters
from src.utils.training_utils import get_input_modality
from src.utils.data_loading import build_pattern_sampler

VERBOSE = True
SAVE_FOLDER_PATH = "/home/a_morelli/models/model_training_logs/PD/representation_extraction"
QUESTIONNAIRES_TO_INCLUDE_HANDEDNESS = [str(q) for q in range(1,14)]

dtype_map = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

def main():
    cfg = load_config()
    params = cfg.get("experiment", {})
    num_workers = cfg.get("num_workers", 4)

    params['amp'] = True
    params['amp_dtype'] = torch.float16  # None = bf16 if the card supports it (Ampere+), otherwise fp16
    params['store_as'] = 'fp16'  # 'fp32', 'fp16', 'bf16'
    out_dtype = dtype_map.get(params['store_as'], torch.float32)
    print(f"Storing representations as {params['store_as']} ({out_dtype})")

    params["data_modality"] = get_input_modality(params["data_modality_name"])
    params['list_of_ids_paths'], params['data_folder'], params['grid_dict_path'] = return_file_paths(params['problem'], 
                                                                                                 params['grouped'], params['pre_training'])
    params = set_automatic_hyperparameters(params)
    SHARD_PATTERN_train = os.path.join(params['data_folder'],"train/worker*_shard-*.tar")
    SHARD_PATTERN_val = os.path.join(params['data_folder'],"val/worker*_shard-*.tar")
    SHARD_PATTERN_test = os.path.join(params['data_folder'],"test/worker*_shard-*.tar")

    grid_dict = load_grid_dict(params)
    pattern_sampler = build_pattern_sampler(params, legacy=False) #pattern sampler is a tuple (sampler, chunk_lookup)
    if pattern_sampler is not None and getattr(pattern_sampler[0], "pairing", False):
        pattern_sampler[0].disable_pairing()   #paired_control: predict on every training subject, as with random_controls
    if pattern_sampler is not None and getattr(pattern_sampler[0], "cycling", False):
        pattern_sampler[0].set_epoch(0)   #predict_on_train: cases use the first-epoch control (deterministic)

    params['norm_mu'],params['norm_std'] = get_mu_std(params, verbose=VERBOSE)
    max_batches=None #None for running all

    exclusion_set, val_exclusion_set, _ = prepare_exclusion_sets_PD(
        params, verbose=VERBOSE, class_col=params['class_col'])
    test_exclusion_set, _, _ = prepare_exclusion_sets_PD(
        params, verbose=VERBOSE, class_col=params['class_col'], test_set=True)

    train_df = pd.read_parquet(params['list_of_ids_paths'])

    model,transform = get_model(name=params['model'], pretrained=params.get('pretrained', True), 
                                   grayscale=params.get('to_grayscale', False), is_lora=params.get('lora_tuning', False))
    transform = get_transforms(params, transform)

    common = dict(worker=num_workers,
                  prefetch_factor=params['prefetch_factor'],
                  exp_params=params, grid_dict=grid_dict,
                  transform=transform, train_df=train_df, persistent_workers=False, 
                  one_only=True,
                  merge_shards=params.get('merge_shards', False),
                  pattern_sampler=pattern_sampler)

    specs = {
        'train': lambda: prepare_loaders_PD(
            exclusion_set=exclusion_set, val_exclusion_set=val_exclusion_set,
            SHARD_PATTERN_train=SHARD_PATTERN_train,
            SHARD_PATTERN_val=SHARD_PATTERN_val,
            force_val=True, **common)[0], #here at each pass the images will be different because of random sampling
        'val':   lambda: prepare_loaders_PD(
            exclusion_set=val_exclusion_set, val_exclusion_set=val_exclusion_set,
            SHARD_PATTERN_train=SHARD_PATTERN_val,
            SHARD_PATTERN_val=SHARD_PATTERN_val, 
            force_val=True, **common)[0], #in val the images will be always the same because of force_val=True
        'test':  lambda: prepare_loaders_PD(
            exclusion_set=test_exclusion_set, val_exclusion_set=test_exclusion_set,
            SHARD_PATTERN_train=SHARD_PATTERN_test,
            SHARD_PATTERN_val=SHARD_PATTERN_test,
            force_val=True, **common)[0],
    }

    frames = [_read_and_release(fn, model, create_row, max_batches, split, amp=params['amp'], amp_dtype=params['amp_dtype'], out_dtype=out_dtype)
              for split, fn in specs.items()]
    df = pd.concat(frames, ignore_index=True)

    print(df["rep"].iloc[0].shape, df["rep"].iloc[0].dtype)
    print(df["rep"].map(lambda x: getattr(x, "shape", None)).value_counts())

    save_results(params, df)
########## PD ################
def _read_and_release(make_loader, model,create_row, max_batches, split, amp=False, amp_dtype=None, out_dtype=torch.float32):
    """Build a loader, read it, then fully tear down its workers."""
    loader = make_loader()
    try:
        df = extract_loader(model,loader, create_row, max_batches=max_batches, amp=amp, amp_dtype=amp_dtype, out_dtype=out_dtype)
        df['split'] = split
        return df
    finally:
        # the iterator owns the worker processes; drop it first
        it = getattr(loader, "_iterator", None)
        if it is not None:
            loader._iterator = None
            del it
        del loader
        gc.collect()

def create_row(qs, sid, smodalities, srepresentations, label=None, smask=None):
    """One row per view. modality_index = position of the view in the step (all_windows:
    X_window 0..11, digit_window 12..21, text_window 22..26), i.e. the order in which the
    windows were cut (chunks in order, force_val=True). present = view_mask: False for a view
    imputed with a blank image because the modality is missing at that step."""
    rows = []
    for i, q in enumerate(qs):
        mods = smodalities[i]
        if isinstance(mods, str):
            mods = [mods]
        for j, (modality, rep) in enumerate(zip(mods, srepresentations[i], strict=True)):   # <- [i]
            rows.append({"subject_id": sid, "q": q, "modality": modality,
                         "rep": rep.numpy(),
                         "label": None if label is None else label.item(), "modality_index": j,
                         "present": True if smask is None else bool(smask[i, j])})
    return rows

def extract_loader(model, loader, create_row, slot_to_q=None, max_batches=None,
                   device=None, amp=False, amp_dtype=None, out_dtype=torch.float32):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    # autocast only makes sense on cuda here; silently disable it elsewhere
    use_amp = bool(amp) and device.type == "cuda"
    if amp and not use_amp:
        print("autocast requested but device is not cuda -> running in full precision")
    if amp_dtype is None:
        # bf16 if the card supports it (Ampere+), otherwise fp16
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Using device: {device}, autocast: {use_amp}" + (f" ({amp_dtype})" if use_amp else ""))

    model.to(device)
    model.eval()

    list_of_rows = []
    n_batch = 0
    counters = [0 for _ in range(13)]
    if slot_to_q is None:
        slot_name = lambda s: f"{s + 1}"
    elif callable(slot_to_q):
        slot_name = slot_to_q
    else:
        slot_name = lambda s: slot_to_q.get(s, f"{s + 1}")

    start_time = time.time()
    with torch.inference_mode():
        for batch in loader:
            frames, seq_ids, slot_ids, lengths, labels, resizing_factors, subject_ids, modalities, *_ = batch
            view_mask = getattr(batch, "view_mask", None)   # (N, k), False = imputed view
            if view_mask is not None:
                view_mask = view_mask.cpu()
            seq_ids  = seq_ids.cpu()
            slot_ids = slot_ids.cpu()
            lengths  = lengths.cpu()
            B = lengths.size(0)
            N = seq_ids.size(0)
            _, k = frames.shape[:2]

            frames = frames.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                representations = model(frames.flatten(0, 1))
            # .float() is a no-op when autocast is off and already fp32
            representations = representations.detach().to(dtype=out_dtype).cpu().view(N, k, -1)   # (N, k, D)
            
            '''print("Representation shape:", representations.shape)
            # raw collated arrays (everything that isn't the image tensor)
            print(f"lengths   ({tuple(lengths.shape)}): {lengths.tolist()}")
            print(f"seq_ids   ({tuple(seq_ids.shape)}): {seq_ids.tolist()}")
            print(f"slot_ids  ({tuple(slot_ids.shape)}): {slot_ids.tolist()}")
            print(f"subject_ids ({len(subject_ids)}): {list(subject_ids)}")
            print(f"modalities ({len(modalities)}): {modalities}")'''

            counts = torch.bincount(seq_ids, minlength=B)
            mismatch = (counts != lengths).nonzero(as_tuple=True)[0].tolist()
            if mismatch:
                raise ValueError(f"Length mismatch for subjects {mismatch}: "
                                 f"lengths={lengths} vs counts={counts.tolist()}")
            for b in range(B):
                #print("Subject: ", b)
                sel = (seq_ids == b).nonzero(as_tuple=True)[0]
                sel = sel[torch.argsort(slot_ids[sel])]
                slots = slot_ids[sel].tolist()
                
                qs = [slot_name(s) for s in slots]
                for q in qs:
                    q_index = int(q) - 1
                    if q_index < 0 or q_index >= len(counters):
                        raise ValueError(f"Questionnaire index {q_index} out of range for counters list.")
                    counters[q_index] += 1
                sid = subject_ids[b] if subject_ids is not None else f"subject_{b}"
                label = labels[b] if labels is not None else None
                smodalities = [modalities[s] for s in sel.tolist()]
                srepresentations = representations[sel]
                #print('smodalities:', smodalities)
                #print('srepresentations',srepresentations.shape)
                smask = view_mask[sel] if view_mask is not None else None
                row = create_row(qs, sid, smodalities, srepresentations, label=label, smask=smask)
                if isinstance(row, list):
                    list_of_rows.extend(row)
                else:
                    list_of_rows.append(row)

            if n_batch % 10 == 0:
                print(f"Processed {n_batch} batches, total rows collected: {len(list_of_rows)}")
                print("#" * 50)

            n_batch += 1
            if max_batches is not None and n_batch >= max_batches:
                break

    elapsed_time = time.time() - start_time
    print(f"Processed {n_batch} batches in {elapsed_time:.2f} seconds, batches per second: {n_batch/elapsed_time:.2f}")
    print(f"Final counts per questionnaire: {counters}", flush=True)
    print("#" * 50)
    return pd.DataFrame(list_of_rows)

def save_results(params, df):
    if params['add_to_existing'] is not None:
        #append to existing file
        df_existing = pd.read_csv(params['add_to_existing'])
        df = pd.concat([df_existing, df], ignore_index=True)
    else:
        timestamp = time.strftime("%d%m%Y_%H%M%S")
        save_folder = os.path.join(SAVE_FOLDER_PATH,params['model'], timestamp)
        os.makedirs(save_folder, exist_ok=True)

        #save as parquet file
        save_name = f"representations_{params['problem']}.parquet"
        save_path = os.path.join(save_folder, save_name)
        df = df.reset_index(drop=True)
        df["rep_idx"] = np.arange(len(df))
        df.to_parquet(save_path, index=False)
        #embs = np.stack(df["rep"].to_numpy())   # (N, 1024)
        #df.drop(columns=["rep"]).to_parquet(save_path, index=False)

        #save the representations in a npy file
        '''npy_save_path = os.path.join(save_folder, "repr.npy")
        np.save(npy_save_path, embs)'''

        #save params to a json file
        params_save_name = f"metadata_{params['problem']}.json"
        json_save_path = os.path.join(save_folder, params_save_name)
        json.dump(params, open(json_save_path, 'w'), indent=4)

        '''
        loading
        df = pd.read_csv("meta.csv")
        embs = np.load("repr.npy")
        df["repr"] = list(embs[df["repr_idx"].to_numpy()])
        '''

    return

########## HANDEDNESS ###########

def melt_df(df,modality,threshold=1):
    exclusion_set = set()
    avail_columns=[f'q_{q}_num_{modality}' for q in QUESTIONNAIRES_TO_INCLUDE_HANDEDNESS]
    df_source = df[['ident_projet', 'lateralite','split'] + avail_columns]
    df_long = df_source.melt(
        id_vars=['ident_projet', 'lateralite','split'], 
        value_vars=avail_columns,
        var_name='original_col', 
        value_name='score'
    )
    print(f"Length of melted df before filtering: {len(df_long)}")

    # 3. Extract the 'q' number from the column name
    # This regex looks for 'q_' followed by digits at the start of the string
    df_long['questionnaire'] = df_long['original_col'].str.extract(r'^q_(\d+)_').astype(int)

    df_long['ident_projet'] = df_long['ident_projet'].astype(str) + '_' + df_long['questionnaire'].astype(str)

    # 2. Filter rows where the score/value is >= 1
    df_filtered = df_long[df_long['score'] < threshold]
    ident_projets_to_exclude = set(df_filtered['ident_projet'].unique())
    df_long = df_long[df_long['score'] >= threshold]

    print(f"Length of melted df after filtering: {len(df_long)}")

    # 4. Drop the temporary columns to get your final desired structure
    new_df = df_long[['ident_projet', 'lateralite','split']].reset_index(drop=True)

    return new_df,ident_projets_to_exclude

def _scalar(x):
    """Convert torch tensors / numpy scalars to plain Python values."""
    if hasattr(x, "item"):      # torch tensor or numpy scalar
        try:
            return x.item()
        except (ValueError, RuntimeError):
            return x            # non-scalar tensor — leave as-is
    return x


def build_row(subject_id, questionnaire, modality_type, label,
              shard_name, img_properties):
    props = dict(img_properties)          # copy so we don't mutate the source
    width, height = props.pop("size")     # split (width, height) into two cols

    return {
        "subject_id":    _scalar(subject_id),
        "questionnaire": _scalar(questionnaire),
        "modality_type": _scalar(modality_type),
        "label":         _scalar(label),
        "shard_name":    shard_name,
        "width":         _scalar(width),
        "height":        _scalar(height),
        "format":        props.pop("format"),
        "num_channels_original": props.pop("num_channels_original"),
        "mode":          props.pop("mode"),
        "ratio":         _scalar(props.pop("ratio")),
        "mean_intensity":     _scalar(props.pop("mean_intensity")),
        "std_intensity":      _scalar(props.pop("std_intensity")),
        "ink_density_binary": _scalar(props.pop("ink_density_binary")),
        **props,   # catch any extra keys you add later, automatically
    }

if __name__ == "__main__":
    main()