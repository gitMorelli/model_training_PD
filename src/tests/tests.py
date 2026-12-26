from __future__ import annotations
import tarfile
import glob
import os
import json
from zipfile import Path
import pandas as pd
import psutil
from PIL import Image
import io
import math
import numpy as np
import cv2
import re
import pickle
import matplotlib.pyplot as plt
import time

from src.tests.test_utils import *
from src.utils.data_loading import pre_load_grid_data,prepare_pre_training, build_pattern_sampler, return_file_paths, return_pattern_df_path
from src.utils.evaluation import plot_probability_trajectories, roc_auc_over_time
from src.scripts.compare_DL_models import get_run, list_runs


def test_read_json(tar_path="/mnt/beegfs01/scratch/a_morelli/extraction/final/data/id_A0C5I2D5.tar"):

    scale_tolerance = 0.1 
    templates_path="/home/a_morelli/datasets/others/template_sizes.json"
    #open the template info
    template_data = json.load(open(templates_path))
    with tarfile.open(tar_path, 'r') as old_tar:
        members = old_tar.getmembers()
        for m in members:
            if m.isfile() and m.name.endswith('.json'):
                #print("Extracting JSON file: ", m.name) #-> id_A0C5I2D5/q10/detections.json
                questionnaire = m.name.split("/")[1][1:] 
                print("Processing questionanire: ", questionnaire) 
                
                f = old_tar.extractfile(m)
                data = json.load(f)
                #print(list(data[0].keys())) #page_number, dimensions, detections
                #get the pages extracted with their dimension
                rescaling_factors = []
                n_images = len(data)
                for page in data:
                    if questionnaire=='8' and page['page_number'] in [1,2]:
                        print("Skipping page ", page['page_number'], " of questionnaire 8 due to known issues with template dimensions.")
                        n_images = len(data) - 2
                        continue
                    page_number = page['page_number']
                    #print(page_number)
                    template_dim = template_data[questionnaire][str(page_number)]
                    #print(template_dim)
                    page_dim = page['dimensions']
                    #print(f"Extracted Dimension: {page_dim}")
                    print(f"Page: {page_number} | Expected Dimension: {template_dim} | Extracted Dimension: {page_dim}")
                    scale_x = page_dim[0]/template_dim[0]
                    scale_y = page_dim[1]/template_dim[1]
                    if abs(scale_x-1)>scale_tolerance or abs(scale_y-1)>scale_tolerance:
                        print(f"Page {page_number} has a scale factor outside the tolerance: (x: {scale_x:.2f}, y: {scale_y:.2f})")
                        rescaling_factors.append((page_number, 1/scale_x, 1/scale_y))
                '''if n_images>0 and len(rescaling_factors)>=int(n_images/2):
                    return True, rescaling_factors
                else:
                    return False, rescaling_factors'''

def test_read_templates(output_path="/home/a_morelli/datasets/others"):
    templates_path="/home/a_morelli/temporary_data/test_parallel_censoring/test_parallelization/current_template"
    templates_files=glob.glob(os.path.join(templates_path, "*.json"))
    template_filenames = [os.path.basename(f) for f in templates_files]
    template_filenames = sorted(template_filenames)
    #remove filenames that contain the letter v
    template_filenames = [f for f in template_filenames if 'v' not in f]
    templates_files = [os.path.join(templates_path, f) for f in template_filenames]
    print("Available templates: ", template_filenames)
    template_sizes = {}
    for template_file in templates_files:
        print("Processing template: ", os.path.basename(template_file))
        #get the list of expected pages and their dimensions
        page_list = get_page_list(json.load(open(template_file)))
        print("Page list from template :", page_list)
        questionnaire = os.path.basename(template_file).split("_")[1].split(".")[0]
        template_pages = {}
        for page in page_list:
            dim = get_page_dimensions(json.load(open(template_file)), page)
            template_pages[page] = dim
            print(f"Page: {page} | Expected Dimension: {dim}")
        template_sizes[questionnaire] = template_pages
    # save the template sizes in a json file
    with open(os.path.join(output_path, "template_sizes.json"), "w") as f:
        json.dump(template_sizes, f, indent=4)
    

def extract_page_number(image_path):
    """
    Estrae il numero X dal nome del file che termina in page_X.png
    """
    match = re.search(r'page_(\d+)\.png$', image_path)
    if match:
        return int(match.group(1))
    return None

def get_page_list(json_data):
    """
    Restituisce una lista ordinata dei numeri di pagina presenti nel JSON.
    """
    page_numbers = []
    for entry in json_data:
        image_path = entry.get('image', '')
        p_num = extract_page_number(image_path)
        if p_num is not None:
            page_numbers.append(p_num)
    return sorted(page_numbers)

def get_page_dimensions(json_data, target_page_number):
    """
    Retrieves the (width, height) of the specified page.
    Returns a tuple (width, height) or None if not found.
    """
    for entry in json_data:
        # Check if this entry corresponds to the target page
        if extract_page_number(entry.get('image', '')) == target_page_number:
            
            # The dimensions are stored inside the 'label' list items
            labels = entry.get('label', [])
            
            if labels:
                # We assume the page dimensions are the same for all labels on that page,
                # so we take them from the first one.
                first_label = labels[0]
                width = first_label.get('original_width')
                height = first_label.get('original_height')
                return width, height
            else:
                # Label list is empty, cannot determine dimensions from this schema
                return None
                
    return None


def get_h5_data():
    id = "A0C5I2D5"
    h5_path = "/mnt/beegfs01/scratch/a_morelli/extraction/final/results_aggregated/final_aggregated_data.h5"
    id_data = get_id_data_from_h5_file(h5_path, id)
    print(f"Data for ID {id}:")
    for q_name, classes in id_data.items():
        print(f"  Questionnaire: {q_name}")
        for class_key, (scalar_val, array_val) in classes.items():
            print(f"    Class: {class_key} | Scalar Value: {scalar_val} | Array Shape: {array_val.shape}")
    #save an example image for a specific questionnaire and modality
    array_val = id_data['q6']['number'][1] #get the array value for q6 number class
    num_tiles = id_data['q6']['number'][0]
    img = save_class_image('q6','number','/home/a_morelli/vscode_projects/model_training/data',array_val,id)
    coords = get_tiles(img,array_val,num_tiles)
    #get the width and height of the first tile
    w = coords[0][0][2]-coords[0][0][0]
    h = coords[0][0][3]-coords[0][0][1]
    print(f"First tile width: {w} | Tile height: {h}")
    img_processed = recolor_border_via_profiles(img, coords)
    print(f"Image size is {img.shape} and number of tiles is {num_tiles} -> average tile size is {img.shape[0]/math.sqrt(num_tiles)}x{img.shape[1]/math.sqrt(num_tiles)}")
    #save the processed image
    save_image_path = os.path.join('/home/a_morelli/vscode_projects/model_training/data', f"{id}_q6_number_processed.png")
    cv2.imwrite(save_image_path, img_processed)

def save_class_image(q_name, class_key, subfolder,array_val,id):
    folder_path_id = os.path.join('/mnt/beegfs01/scratch/a_morelli/extraction/final/data', f"id_{id}")
    if not os.path.exists(folder_path_id+'.tar'):
        print(f"Tar file not found for ID {id} at expected path: {folder_path_id+'.tar'}")
        return

    with tarfile.open(folder_path_id+'.tar', 'r') as tar:
        #print the filenames in the tar to check the structure
        '''for member in tar.getmembers():
            print(member.name)'''
        image_path_in_tar = os.path.join(f"id_{id}", f"{q_name}",f"{class_key}.png")
        if image_path_in_tar in tar.getnames():
            image_file = tar.extractfile(image_path_in_tar)
            if image_file is not None:
                image_data = image_file.read()
                img = Image.open(io.BytesIO(image_data)).convert("RGB")
                img_cv2 = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                #draw the coordinates on the image
                img_with_coords = draw_coordinates_on_image(img_cv2, array_val)
                #save the image
                save_image_path = os.path.join(subfolder, f"{id}_{q_name}_{class_key}_with_coords.png")
                cv2.imwrite(save_image_path, img_with_coords)
            else:
                print(f"Could not extract {image_path_in_tar} from tar archive {folder_path_id+'.tar'}")
        else:
            print(f"Image {image_path_in_tar} not found in tar archive {folder_path_id+'.tar'}")
    return img_cv2

def draw_coordinates_on_image(image, coords, color=(0, 255, 0), thickness=1):
    """
    Draws vertical and horizontal lines based on a (2, N) array.
    
    Args:
        image (np.ndarray): The input image.
        coords (np.ndarray): Array of shape (2, N). 
                             coords[0, :] contains x-coordinates.
                             coords[1, :] contains y-coordinates.
        color (tuple): BGR color of the lines.
        thickness (int): Thickness of the lines.
    """
    # Create a copy to avoid modifying the original image array
    output_img = image.copy()
    h, w = output_img.shape[:2]
    
    # Iterate through the N columns
    num_points = coords.shape[1]
    
    for i in range(num_points):
        # 1. Draw Vertical Line at x = coords[0, i]
        x = int(coords[0, i])
        # Line from (x, 0) to (x, height)
        cv2.line(output_img, (x, 0), (x, h), color, thickness)
        
        # 2. Draw Horizontal Line at y = coords[1, i]
        y = int(coords[1, i])
        # Line from (0, y) to (width, y)
        cv2.line(output_img, (0, y), (w, y), color, thickness)
        
    return output_img


def get_tiles(image,coords,num_tiles):
    # Create a copy to avoid modifying the original image array
    h, w = image.shape[:2]
    #identify all the tiles defined by the coordinates
    #build the list of UL coordinates
    new_coords = []
    x_coords = [0]+sorted(list(coords[0, :]))+[w]
    y_coords = [0]+sorted(list(coords[1, :]))+[h]
    size = len(x_coords)-1
    processed_tiles=0
    for i in range(size):
        for j in range(size):
            processed_tiles+=1
            if processed_tiles<=num_tiles:
                new_coords.append([(int(x_coords[j]), int(y_coords[i]),int(x_coords[j+1]), int(y_coords[i+1])),processed_tiles])
            else:
                new_coords.append([(int(x_coords[j]), int(y_coords[i]),int(x_coords[j+1]), int(y_coords[i+1])),-1]) #empty tiles
    return new_coords


def recolor_border_via_profiles(image, coords, black_tolerance=5):
    img = image.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, black_tolerance, 255, cv2.THRESH_BINARY)

    
    for tile in coords:
        x1, y1, x2, y2 = tile[0]
        tile_num = tile[1]
        tile_img = thresh[y1:y2, x1:x2]
        # Compute the sum of pixel values along rows and columns
        x_profile = np.sum(tile_img, axis=0)
        y_profile = np.sum(tile_img, axis=1)

        # 4. Find the indices where the profiles are greater than 0
        # This means there is at least one non-black pixel in that row/column
        x_content_indices = np.where(x_profile > 0)[0]
        y_content_indices = np.where(y_profile > 0)[0]

        # Handle the edge case where the image is entirely black
        if len(x_content_indices) == 0 or len(y_content_indices) == 0 or tile_num==-1:
            #set the tile to white
            image[y1:y2, x1:x2] = 255
            continue
        
        # 5. Identify the bounding box coordinates
        # The first and last indices represent the edges of the core content
        x_min, x_max = x_content_indices[0], x_content_indices[-1]
        y_min, y_max = y_content_indices[0], y_content_indices[-1]

        # 7. Create a white background of the original image size
        white_background = np.full_like(img[y1:y2,x1:x2], 255)

        # 8. Paste the core image into the exact same position on the white canvas
        white_background[y_min:y_max+1, x_min:x_max+1] = img[y1+y_min:y1+y_max+1, x1+x_min:x1+x_max+1].copy()

        image[y1:y2, x1:x2] = white_background.copy()
    return image

def inspect_00000():
    id_to_check = 'F1A0F2H5'
    group_to_check = '0998'
    load_path = "/home/a_morelli/datasets/id_lists/final_data_for_training.parquet"
    csv_data = pd.read_parquet(load_path)
    csv_data['subject_id'] = csv_data['unique_id'].str.split('_').str[0]
    csv_data['group_id'] = csv_data['unique_id'].str.split('_').str[1]
    #filter the csv_data to only include the id_to_check
    csv_data = csv_data[csv_data['subject_id'] == id_to_check]
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(csv_data) 
    '''
    csv_data = csv_data[csv_data['group_id'] == group_to_check]
    csv_data = csv_data[['group_id','subject_id','unique_id','case_control','grid_pattern','case_grid_pattern']]
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(csv_data)'''


def prepare_pre_training_data():
    load_path = "/home/a_morelli/datasets/id_lists/final_table_for_matching_splitted_13_7_26.csv"
    csv_data = pd.read_csv(load_path)
    selected = pd.read_parquet("/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet")
    pre_training_df = prepare_pre_training(csv_data, selected)
    pre_training_df['case_grid_pattern'] = pre_training_df['grid_pattern']
    #save the pre_training_df to a parquet file
    save_path = load_path.replace(".csv", "_pre_training.parquet")
    pre_training_df.to_parquet(save_path, index=False)
    print(f"Pre-training data saved to {save_path}")

def view_params():
    load_path = "/mnt/beegfs02/scratch/a_morelli/model_training/PD/resnet18_model_results/checkpoints/v_21/exp_params.pkl"
    with open(load_path, "rb") as f:
        exp_params = pickle.load(f)
    print("Experiment Parameters:")
    for key, value in exp_params.items():
        print(f"{key}: {value}")


def copy_folder(src, dst, overwrite=False):
    import shutil
    import sys
    from pathlib import Path
    src, dst = Path(src), Path(dst)

    if not src.is_dir():
        sys.exit(f"Source is not a directory: {src}")
    if dst.exists() and not overwrite:
        sys.exit(f"Destination already exists: {dst} (pass overwrite=True to merge)")

    # copytree with dirs_exist_ok lets a re-run fill in missing files
    shutil.copytree(src, dst, dirs_exist_ok=overwrite, symlinks=False)

    # verify: compare file counts and total bytes
    def stats(root):
        files = [p for p in Path(root).rglob("*") if p.is_file()]
        return len(files), sum(p.stat().st_size for p in files)

    n_src, sz_src = stats(src)
    n_dst, sz_dst = stats(dst)

    print(f"source:      {n_src} files, {sz_src / 1e9:.2f} GB")
    print(f"destination: {n_dst} files, {sz_dst / 1e9:.2f} GB")

    if n_src == n_dst and sz_src == sz_dst:
        print("OK — counts and sizes match")
    else:
        sys.exit("MISMATCH — copy is incomplete or corrupted")

def check_wds_signature():
    import inspect
    import webdataset as wds
    print(inspect.signature(wds.WebDataset.__init__))

def check_n_subjects_exclusion_criteria():
    N_Q = 13
    
    
    def combined_pattern(grid: str, case_grid: str) -> str:
        """Elementwise logical AND of two '0'/'1' strings."""
        return "".join(
            "1" if a == "1" and b == "1" else "0" for a, b in zip(grid, case_grid)
        )
    
    
    def _row_has_future_signal(row, start_offset: int) -> bool:
        combo = combined_pattern(row["grid_pattern"], row["case_grid_pattern"])
        start = max(int(row["last_avail_q"]) + start_offset, 0)
        return "1" in combo[start:N_Q]
    
    
    def summarize_splits(
        df: pd.DataFrame,
        start_offset: int = 0,
        id_col: str = "unique_id",
        splits=("train", "val"),
        verbose: bool = True,
        group_col='case_control'
    ) -> pd.DataFrame:
        """Print and return unique-id counts before/after filtering.
    
        An id is kept if ANY of its rows satisfies the rule (relevant only if
        the same unique_id appears on multiple rows; harmless otherwise).
        """
        d = df.copy()
        d["_keep_row"] = d.apply(_row_has_future_signal, axis=1, start_offset=start_offset)
    
        kept_ids = set(d.loc[d["_keep_row"], id_col].unique())
    
        records = []
        for split in splits:
            sub = d[d["split"] == split]
            for cc in sorted(sub[group_col].unique()):
                g = sub[sub[group_col] == cc]
                ids = set(g[id_col].unique())
                before = len(ids)
                after = len(ids & kept_ids)
                records.append(
                    {
                        "split": split,
                        "case_control": cc,
                        "n_before": before,
                        "n_after": after,
                        "n_removed": before - after,
                        "pct_kept": 100 * after / before if before else float("nan"),
                    }
                )
    
        summary = pd.DataFrame.from_records(records)
    
        if verbose:
            for split in splits:
                print(f"=== split: {split} ===")
                block = summary[summary["split"] == split]
                if block.empty:
                    print("  (no rows)")
                    continue
                for _, r in block.iterrows():
                    print(
                        f"  {group_col}={r.case_control}: "
                        f"{r.n_before:>8,} unique ids  ->  {r.n_after:>8,} after filtering "
                        f"({r.pct_kept:5.1f}% kept, {r.n_removed:,} removed)"
                    )
                print(
                    f"  total       : {block.n_before.sum():>8,} unique ids  ->  "
                    f"{block.n_after.sum():>8,} after filtering"
                )
                print()
    
        return summary

    load_path = "/mnt/beegfs02/scratch/a_morelli/model_training/PD/resnet18_model_results/checkpoints/v_21/PD_training_set_20_07_26.parquet"
    data = pd.read_parquet(load_path)

    summarize_splits(data, group_col="diag_park_final1_quest")

    columns = data.columns
    for col in columns:
        print(f"Column: {col}")

def repack_grid_dict():
    """Run once to convert the grid_dict pickle into packed numpy arrays."""
    import numpy as np
    import pickle
    import random

    exp_params = {}
    exp_params['use_grid'] = True
    exp_params['grid_dict_path'] = '/home/a_morelli/datasets/id_lists/h5/PD_data_h5.pkl'
    #"/home/a_morelli/datasets/id_lists/h5/pre_training_data_h5_21_07_26.pkl"
    save_dir = os.path.dirname(exp_params['grid_dict_path'])
    save_dir = os.path.join(save_dir, os.path.basename(exp_params['grid_dict_path']).replace(".pkl", ""))

    def load_grid_dict_local(exp_params):
        if exp_params['use_grid']:
            with open(exp_params['grid_dict_path'], "rb") as f:
                grid_dict = pickle.load(f)
            print("Grid dictionary loaded successfully. Number of entries:", len(grid_dict))
            return grid_dict
        else:
            print("Grid usage is disabled. No grid dictionary will be loaded.")
            return None

    grid_dict = load_grid_dict_local(exp_params)

    # ---------------------------------------------------------------- pack data
    keys = []        # (id, q_name, class_key) triples
    scalars = []
    arrays = []

    for id_, q_dicts in grid_dict.items():
        for q_name, class_dicts in q_dicts.items():
            for class_key, (scalar, arr) in class_dicts.items():
                keys.append((id_, q_name, class_key))
                scalars.append(scalar)
                arrays.append(np.asarray(arr))

    lengths = np.array([a.shape[1] for a in arrays], dtype=np.int64)   # number of columns
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    data = np.concatenate(arrays, axis=1)     # Concatenate all the 2xN_i arrays in a single 2xN array
    #we will slice from this one big array using the offsets to get the original arrays back

    print("value range:", data.min() if data.size else "empty",
          data.max() if data.size else "")

    scalars_arr = np.asarray(scalars)

    print(f"entries: {len(keys):,}")
    print(f"data: shape={data.shape}, dtype={data.dtype}, {data.nbytes/1e9:.2f} GB")
    print(f"scalars: dtype={scalars_arr.dtype}")

    # downcast BEFORE verification so the check validates exactly what gets saved
    data = data.astype(np.int32)          # verified: value range fits int32
    scalars_arr = scalars_arr.astype(np.int32)

    # ---------------------------------------------------------------- build integer-coded index
    ids     = sorted({k[0] for k in keys})
    q_names = sorted({k[1] for k in keys})
    c_keys  = sorted({k[2] for k in keys})
    id_code = {v: i for i, v in enumerate(ids)}
    q_code  = {v: i for i, v in enumerate(q_names)}
    c_code  = {v: i for i, v in enumerate(c_keys)}

    NQ, NC = len(q_names), len(c_keys)
    n_codes = len(ids) * NQ * NC
    print(f"vocab sizes: ids={len(ids):,}  q_names={NQ}  class_keys={NC}")
    print(f"n_codes (dense table size): {n_codes:,}  "
          f"-> int32 table = {n_codes * 4 / 1e9:.2f} GB")

    assert n_codes < 200_000_000, (
        f"n_codes={n_codes:,} too large for a dense table; "
        "switch to the sorted-codes + searchsorted variant instead")

    #every triple is collapsed into a single integer "code" using mixed-radix (row-major) encoding
    codes = np.array(
        [(id_code[a] * NQ + q_code[b]) * NC + c_code[c] for a, b, c in keys],
        dtype=np.int64)
    assert len(np.unique(codes)) == len(codes), "duplicate (id, q_name, class_key) triples!"

    # dense code -> entry index table, -1 = absent
    #entry_of_code is a dense reverse-lookup table of length n_codes, initialized to -1 (meaning "no such entry")
    entry_of_code = np.full(n_codes, -1, dtype=np.int32)
    entry_of_code[codes] = np.arange(len(codes), dtype=np.int32)

    vocabs = {"id": id_code, "q": q_code, "c": c_code, "NQ": NQ, "NC": NC}

    # ---------------------------------------------------------------- verify
    def grid_lookup(id_, q_name, class_key):
        code = (vocabs["id"][id_] * vocabs["NQ"] + vocabs["q"][q_name]) * vocabs["NC"] \
               + vocabs["c"][class_key]
        i = entry_of_code[code]
        if i < 0:
            raise KeyError((id_, q_name, class_key))
        lo, hi = offsets[i], offsets[i + 1]
        return scalars_arr[i], data[:, lo:hi]   # shape (2, N_i), zero-copy view

    # 1. structural checks (exhaustive)
    n_orig = sum(len(cd) for qd in grid_dict.values() for cd in qd.values())
    assert n_orig == len(keys), f"entry count mismatch: {n_orig} vs {len(keys)}"
    assert offsets[-1] == data.shape[1], "offsets don't cover data"
    assert (entry_of_code >= 0).sum() == len(keys), "dense table entry count mismatch"

    # 2. value check on a random sample (set n_check = len(keys) for a full pass)
    n_check = 5000
    rng = random.Random(0)
    for id_, q_name, class_key in rng.sample(keys, min(n_check, len(keys))):
        orig_scalar, orig_arr = grid_dict[id_][q_name][class_key]
        new_scalar, new_arr = grid_lookup(id_, q_name, class_key)

        assert np.isclose(new_scalar, orig_scalar), \
            f"scalar mismatch at {(id_, q_name, class_key)}: {orig_scalar} vs {new_scalar}"
        orig_arr = np.asarray(orig_arr)
        assert new_arr.shape == orig_arr.shape, \
            f"shape mismatch at {(id_, q_name, class_key)}: {orig_arr.shape} vs {new_arr.shape}"
        assert np.allclose(new_arr, orig_arr), \
            f"array values mismatch at {(id_, q_name, class_key)}"

    # 3. absence check: a code with no entry must raise KeyError / return -1
    absent = np.flatnonzero(entry_of_code < 0)
    if len(absent):
        assert entry_of_code[absent[0]] == -1
        print(f"absent codes: {len(absent):,} (correctly marked -1)")

    print(f"verification passed on {min(n_check, len(keys)):,} random entries "
          f"+ structural checks")

    # ---------------------------------------------------------------- save
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "grid_data.npy"), data)
    np.save(os.path.join(save_dir, "grid_offsets.npy"), offsets)
    np.save(os.path.join(save_dir, "grid_scalars.npy"), scalars_arr)
    np.save(os.path.join(save_dir, "grid_entry_of_code.npy"), entry_of_code)
    with open(os.path.join(save_dir, "grid_vocabs.pkl"), "wb") as f:
        pickle.dump(vocabs, f)
    print(f"saved to {save_dir}: grid_data.npy, grid_offsets.npy, "
          f"grid_scalars.npy, grid_entry_of_code.npy, grid_vocabs.pkl")

def get_grid_properties():
    exp_params = {}
    exp_params['use_grid'] = True
    exp_params['grid_dict_path'] = '/home/a_morelli/datasets/id_lists/h5/PD_data_h5.pkl'

    def load_grid_dict_local(exp_params):
        if exp_params['use_grid']:
            with open(exp_params['grid_dict_path'], "rb") as f:
                grid_dict = pickle.load(f)
            print("Grid dictionary loaded successfully. Number of entries:", len(grid_dict))
            return grid_dict
        else:
            print("Grid usage is disabled. No grid dictionary will be loaded.")
            return None

    grid_dict = load_grid_dict_local(exp_params)


    def grid_stats(arr):
        arr = np.asarray(arr)
        x = np.sort(arr[0])          # x coords of vertical lines
        #add coordinate 0
        x = np.insert(x, 0, 0)
        y = np.sort(arr[1])          # y coords of horizontal lines
        y = np.insert(y, 0, 0)
        widths  = np.diff(x)         # chunk widths  (N-1 values)
        heights = np.diff(y)         # chunk heights (N-1 values)

        def stats(v, prefix):
            if v.size == 0:          # single line -> no gaps
                return {f"{prefix}_mean": np.nan,
                        f"{prefix}_median": np.nan,
                        f"{prefix}_std": np.nan}
            return {f"{prefix}_mean":   v.mean(),
                    f"{prefix}_median": np.median(v),
                    f"{prefix}_std":    v.std()}   # ddof=0 (population)

        return {
            "x_span": x[-1] - x[0],
            "y_span": y[-1] - y[0],
            **stats(widths,  "width"),
            **stats(heights, "height"),
        }

    rows = []
    for id_, q_dicts in grid_dict.items():
        for q_name, class_dicts in q_dicts.items():
            for class_key, (scalar, arr) in class_dicts.items():
                rows.append({"id": id_, "q": q_name, "class": class_key,
                            **grid_stats(arr)})

    df = pd.DataFrame(rows)
    
    # numeric columns to describe (everything except the index columns)
    stat_cols = [c for c in df.columns if c not in ("id", "q", "class")]

    out_path = "/home/a_morelli/vscode_projects/model_training/results/tests/grid_stats_by_q_class.txt"

    with open(out_path, "w") as f:
        for class_val in sorted(df["class"].unique()):
            sub = df[df["class"] == class_val]

            f.write(f"class = {class_val}   "
                    f"(n = {len(sub)}) ---\n")
            f.write(sub[stat_cols].describe().to_string())
            f.write("\n\n")
        f.write("\n\n")
        f.write("=" * 70 + "\n")
        f.write("GROUPED BY QUESTIONNAIRE\n")
        f.write("=" * 70 + "\n\n")
        for q_val in sorted(df["q"].unique()):          # q = 1 .. 13
            f.write("=" * 70 + "\n")
            f.write(f"GROUP  q = {q_val}\n")
            f.write("=" * 70 + "\n\n")

            q_df = df[df["q"] == q_val]

            for class_val in sorted(q_df["class"].unique()):
                sub = q_df[q_df["class"] == class_val]

                f.write(f"--- q = {q_val} | class = {class_val}   "
                        f"(n = {len(sub)}) ---\n")
                f.write(sub[stat_cols].describe().to_string())
                f.write("\n\n")

            f.write("\n")

    print(f"saved to {out_path}")


def get_normalization_values():
    input_file = "/home/a_morelli/datasets/others/dataset_overview.csv"
    df = pd.read_csv(input_file)
    pix_sum = df['pixel_sum'].sum()                
    pix_sqsum = df['pixel_sq_sum'].sum()           
    pix_count = df['num_pixels'].sum()             
    mean = pix_sum / pix_count                  
    var  = pix_sqsum / pix_count - mean ** 2
    std  = np.sqrt(np.clip(var, 0, None))                          # clamp guards tiny negative drift
    print("Normalization values:")
    print(f"Mean: {mean}")
    print(f"Std: {std}")


def inspect_fold_per_step():
    load_path = "/home/a_morelli/models/model_training_logs/PD/cross_val/resnet18_model_results/checkpoints/v_3/fold_0_results.csv"
    csv_data = pd.read_csv(load_path)
    columns = csv_data.columns
    for col in columns:
        print(f"Column: {col}")
    #print unique values for the column slot
    unique_slots = csv_data['slot'].unique()
    print(f"Unique values for column 'slot': {unique_slots}")
    #plot_probability_trajectories(csv_data, save_path="/home/a_morelli/vscode_projects/model_training/results/tests")
    #check the Nans for the case_dt column
    nan_case_dt = csv_data['case_dt'].isna().sum()
    print(f"Number of NaN values in column 'case_dt': {nan_case_dt}")
    #show rows where case_dt is NaN
    nan_case_dt_rows = csv_data[csv_data['case_dt'].isna()]
    #print(f"Rows where 'case_dt' is NaN:\n{nan_case_dt_rows}")
    #i can drop the nans cause a timestep is na only if the grid_pattern was 1 and the rempli_pattern was 0 (which is unreliable)
    csv_data = csv_data.dropna(subset=['case_dt'])
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(csv_data.head())

    return

    load_path = "/home/a_morelli/models/model_training_logs/PD/cross_val/resnet18_model_results/checkpoints/v_3/PD_training_set_20_07_26.parquet"
    metadata = pd.read_parquet(load_path)
    columns = metadata.columns
    for col in columns:
        print(f"Column: {col}")
    
    #add the case_control, rempli_pattern, case_pattern, grid_pattern, case_grid_pattern columns to the nan_case_dt_rows dataframe by merging with the metadata dataframe on the unique_id column
    nan_case_dt_rows = nan_case_dt_rows.merge(metadata[['unique_id', 'case_control', 'rempli_pattern', 'case_pattern', 'grid_pattern', 'case_grid_pattern']], on='unique_id', how='left')
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(f"Rows where 'case_dt' is NaN after merging with metadata:\n{nan_case_dt_rows}")

def analyze_per_step_results():
    load_path = "/home/a_morelli/models/model_training_logs/PD/resnet18_model_results/checkpoints/v_36/per_step_predictions.csv"
    #load_path = "/home/a_morelli/models/model_training_logs/PD/resnet18_model_results/checkpoints/v_36/pre_diagnosis/per_step_predictions.csv"
    predictions = pd.read_csv(load_path)
    save_path = "/home/a_morelli/vscode_projects/model_training/results/tests"
    for n in [3, 5, 10, 20, 30]:
        plot_probability_trajectories(predictions, n_steps=n, ax=None,
                                    class_names=("negative", "positive"),
                                    min_count=1, save_path=save_path, save_name=f"a_probability_trajectories_{n}")
    '''plot_probability_trajectories_2(predictions, n_steps=1, ax=None,
                                    class_names=("negative", "positive"),
                                    min_count=1, save_path=save_path, save_name=f"1year_new_probability_trajectories", step_is_years=True)'''


def examine_rempli_pattern_grid_pattern():
    load_path = "/home/a_morelli/models/model_training_logs/PD/cross_val/resnet18_model_results/checkpoints/v_3/PD_training_set_20_07_26.parquet" 
    csv_data = pd.read_parquet(load_path)
    columns = csv_data.columns
    for col in columns:
        print(f"Column: {col}")
    #count the number of rows for which i have a mismatch
    mask = csv_data.apply(
        lambda row: any(g == '1' and r == '0' for g, r in zip(row['grid_pattern'], row['rempli_pattern'])),
        axis=1
    )

    count = mask.sum()
    print(f"Number of rows with mismatch: {count}")

    sample_indices = csv_data[mask].index[:5].tolist()
    sample_ids = csv_data.loc[sample_indices, 'unique_id'].tolist()
    print(f"Unique IDs of 5 mismatched rows: {sample_ids}")

    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(csv_data[mask].head(5))

    #load_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet" #Number of rows with mismatch(pattern/grid_pattern): 85; case_pattern/case_grid_pattern: 254
    #load_path = "/home/a_morelli/models/model_training_logs/PD/cross_val/resnet18_model_results/checkpoints/v_3/PD_training_set_20_07_26.parquet"  ; (p/g)85

def debug_GRID_PATTERN_REMPLI_PATTERN():
    print("Patterns in training df")
    load_path = "/home/a_morelli/models/model_training_logs/PD/cross_val/resnet18_model_results/checkpoints/v_3/PD_training_set_20_07_26.parquet" 
    csv_data = pd.read_parquet(load_path)
    #create an ident_projet column by taking the characters of unique_id before '_'
    csv_data['ident_projet'] = csv_data['unique_id'].str.split('_').str[0]
    sample_ids = ['N4I7V1L9']
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(csv_data[csv_data['ident_projet'].isin(sample_ids)][['unique_id','rempli_pattern','grid_pattern']])

    print("Patterns in original df")
    load_path = "/home/a_morelli/datasets/id_lists/final_table_with_all_info_8_7_26.csv" 
    csv_data = pd.read_csv(load_path,encoding='cp1252')
    avail_columns = [f"q_{q}_avail" for q in range(1, 14)]
    avail_ref_columns = [f"q_{q}_avail_ref" for q in range(1, 14)]
    avail_cens_columns = [f"q_{q}_avail_cens" for q in range(1, 14)]
    grid_file_avail_columns = [f"q_{q}_grid_file_avail" for q in range(1, 14)]
    #slecte the indet_projet==selected_id, print the avai_ref_coumns and the grid_file_avail columns for that row (avail_ref_columns[i], grid_file_avail_columns[i]) for i in range(13)
    selected_row = csv_data[csv_data['ident_projet'].isin(sample_ids)]
    if not selected_row.empty:
        print(f"Selected row for ident_projet={sample_ids[0]}:")
        for i in range(13):
            avail = selected_row[avail_columns[i]].values[0]
            avail_ref = selected_row[avail_ref_columns[i]].values[0]
            grid_file_avail = selected_row[grid_file_avail_columns[i]].values[0]
            print(f"Questionnaire {i+1}: avail={avail}, avail_ref={avail_ref}, grid_file_avail={grid_file_avail}")
    
    print("Patterns in prematched df (full)")
    load_path = "/home/a_morelli/datasets/id_lists/final_table_for_matching_splitted_13_7_26.csv"
    csv_data = pd.read_csv(load_path)
    #csv_data['ident_projet'] = csv_data['unique_id'].str.split('_').str[0]
    selected_row = csv_data[csv_data['ident_projet'].isin(sample_ids)]
    avail_columns = [f"q_{q}_avail" for q in range(1, 14)]
    grid_columns = [f"q_{q}_grid_file_avail" for q in range(1, 14)]
    if not selected_row.empty:
        print(f"Selected row for ident_projet={sample_ids[0]}:")
        for i in range(13):
            avail = selected_row[avail_columns[i]].values[0]
            grid_file_avail = selected_row[grid_columns[i]].values[0]
            print(f"Questionnaire {i+1}: avail={avail}, grid_file_avail={grid_file_avail}")

def plot_roc_auc_over_time():
    load_path = "/home/a_morelli/models/model_training_logs/PD/feature_extraction/17092026/trained_models/xgb/v_13/results_per_step.csv"
    results_per_step = pd.read_csv(load_path)
    save_path = "/home/a_morelli/vscode_projects/model_training/results/tests/roc"
    os.makedirs(save_path, exist_ok=True)
    print([col for col in results_per_step.columns])
    res,_ = roc_auc_over_time(
        results_per_step, step=2,window=1, pred_col="probability_1", true_col="true_label",
        save_path=save_path, save_name="roc_auc_over_time.pdf",percentiles=(5, 99)
    )

def explore_covariates():
    df = pd.read_parquet("/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet")
    train_df = df[df['split']=='train']
    columns_of_interest = ['etudegp', 'profq2', 'lateralite', 'relative_age']+[f'case_dt_dateq{i}' for i in range(1, 14)]
    #for eachcolumn return the type the number of nans, and the number of unique values (or the range if continuous)
    for col in columns_of_interest:
        print(f"Column: {col}")
        print(f"Type: {train_df[col].dtype}")
        print(f"Number of NaNs: {train_df[col].isnull().sum()}")
        n_unique=train_df[col].nunique()
        print(f"Number of unique values: {n_unique}")
        if n_unique <= 10:
            print(f"Unique values: {train_df[col].unique()}")
        if train_df[col].dtype in ['int64', 'float64']:
            print(f"Range: {train_df[col].min()} - {train_df[col].max()}")
        print("####################################")

def inspect_feature_importances():
    load_path = os.path.join("/home/a_morelli/models/model_training_logs/PD/feature_extraction/",
                             "17092026/trained_models/xgb/v_6/feature_importance.csv")
    df = pd.read_csv(load_path)
    print(f"Columns in the feature importance dataframe: {df.columns.tolist()}")

    per_prop = df.groupby("prop")["importance"].sum().sort_values(ascending=False)
    for prop, importance in per_prop.items():
        print(f"Property: {prop}, Total Importance: {importance}")
    #print(f"Feature importance per key:\n{per_key}")
    '''
    per_prop = imp_df.groupby("prop")["importance"].sum().sort_values(ascending=False)
            per_key  = imp_df.groupby("key")["importance"].sum().sort_values(ascending=False)
            print(f"Feature importance per property:\n{per_prop}")
            print(f"Feature importance per key:\n{per_key}")
            imp_df.to_csv(os.path.join(save_dir, "feature_importance.csv"), index=False)
            print(f"Feature importance saved to {os.path.join(save_dir, 'feature_importance.csv')}")
            '''

def compare_feature_importances():
    load_path_1 = os.path.join("/home/a_morelli/models/model_training_logs/PD/feature_extraction/",
                             "17092026/trained_models/xgb/v_2/feature_importance.csv")
    load_path_2 = os.path.join("/home/a_morelli/models/model_training_logs/PD/feature_extraction/",
                             "17092026/trained_models/xgb/v_6/feature_importance.csv")
    df_1 = pd.read_csv(load_path_1)
    df_2 = pd.read_csv(load_path_2)

    per_prop_1 = df_1.groupby("prop")["importance"].sum().sort_values(ascending=False)
    per_prop_2 = df_2.groupby("prop")["importance"].sum().sort_values(ascending=False)

    #get the five best properties for each dataframe
    best_props_1 = per_prop_1.head(5)
    best_props_2 = per_prop_2.head(5)
    #for each best property of the first df show the importande, the importance in the second df and the difference
    print("Comparison of feature importances:")
    for prop in best_props_1.index:
        importance_1 = best_props_1[prop]
        importance_2 = per_prop_2.get(prop, 0)
        difference = importance_1 - importance_2
        print(f"Property: {prop}, Importance in df1: {importance_1}, Importance in df2: {importance_2}, Difference: {difference}")
    print("\n")
    for prop in best_props_2.index:
        importance_2 = best_props_2[prop]
        importance_1 = per_prop_1.get(prop, 0)
        difference = importance_2 - importance_1
        print(f"Property: {prop}, Importance in df2: {importance_2}, Importance in df1: {importance_1}, Difference: {difference}")

def compare_group_feature_importances(version_1="v_19", version_2="v_20",
                                      top_n=5, save_dir="/home/a_morelli/vscode_projects/model_training/results/tests"):
    from matplotlib import pyplot as plt
    BASE_DIR = ("/home/a_morelli/models/model_training_logs/PD/feature_extraction/"
            "17092026/trained_models/xgb")


    def _comparison_table(best, other_all, name_this, name_other):
        """One row per top group: importance here, importance in the other model, difference."""
        rows = []
        for prop, imp in best.items():
            imp_other = other_all.get(prop, 0.0)
            rows.append({
                "Group": prop,
                f"Importance {name_this}": imp,
                f"Importance {name_other}": imp_other,
                "Difference": imp - imp_other,
            })
        return pd.DataFrame(rows)


    def _save_table_png(df, title, out_path, fmt="{:.4f}", dpi=300):
        """Render a DataFrame as a clean table image for slides."""
        cell_text = [[str(row.iloc[0])] + [fmt.format(v) for v in row.iloc[1:]]
                    for _, row in df.iterrows()]

        fig, ax = plt.subplots(figsize=(8, 0.4 * (len(df) + 1)))
        ax.axis("off")
        table = ax.table(cellText=cell_text, colLabels=list(df.columns),
                        cellLoc="center", bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.auto_set_column_width(col=list(range(len(df.columns))))

        diff_col = list(df.columns).index("Difference")
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("#cccccc")
            if r == 0:  # header
                cell.set_facecolor("#2f4b7c")
                cell.set_text_props(color="white", weight="bold")
            elif c == diff_col:  # tint positive / negative differences
                val = df.iloc[r - 1, diff_col]
                cell.set_facecolor("#e3f2e1" if val > 0 else "#f9e0e0" if val < 0 else "white")
            else:
                cell.set_facecolor("white" if r % 2 else "#f5f7fa")

        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    df_1 = pd.read_csv(os.path.join(BASE_DIR, version_1, "feature_importance.csv"))
    df_2 = pd.read_csv(os.path.join(BASE_DIR, version_2, "feature_importance.csv"))

    per_prop_1 = df_1.groupby("group")["importance_mean"].sum().sort_values(ascending=False)
    per_prop_2 = df_2.groupby("group")["importance_mean"].sum().sort_values(ascending=False)

    table_1 = _comparison_table(per_prop_1.head(top_n), per_prop_2, version_1, version_2)
    table_2 = _comparison_table(per_prop_2.head(top_n), per_prop_1, version_2, version_1)

    os.makedirs(save_dir, exist_ok=True)
    path_1 = os.path.join(save_dir, f"top_groups_{version_1}_vs_{version_2}.png")
    path_2 = os.path.join(save_dir, f"top_groups_{version_2}_vs_{version_1}.png")
    _save_table_png(table_1, f"Top {top_n} groups in {version_1}", path_1)
    _save_table_png(table_2, f"Top {top_n} groups in {version_2}", path_2)

    print(table_1.to_string(index=False), "\n")
    print(table_2.to_string(index=False))
    print(f"\nSaved:\n  {path_1}\n  {path_2}")
    return table_1, table_2

# MARK: inspect files
def inspect_statistics_PD():
    df = pd.read_csv("/home/a_morelli/models/model_training_logs/PD/feature_extraction/17092026/statistics_PD.csv")
    print(f"Number of unique subject_ids in the train split: {df[df['split']=='train']['subject_id'].nunique()}")
    print(f"Number of unique subject_ids in the val split: {df[df['split']=='val']['subject_id'].nunique()}")
    print(f"Number of unique subject_ids in the test split: {df[df['split']=='test']['subject_id'].nunique()}")
    return
    columns = list(df.columns)
    print(f"Number of columns in the dataframe: {len(columns)}")
    print(f"Columns in the dataframe: {columns}")
    #only count the columns that start with 'q1_text_original'
    q1_text_original_columns = [col for col in columns if col.startswith('q1_')]
    print(f"Number of columns that start with 'q1_text_original': {len(q1_text_original_columns)}")
    for col in q1_text_original_columns:
        print(f"Column: {col}")   

def open_exp_parameters():
    #path = "/home/a_morelli/models/model_training_logs/pre_trained_models/E3N/convnext_tiny_model_results/checkpoints/v_2/exp_params.pkl"
    path = "/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_48/exp_params.pkl"
    path = "/home/a_morelli/models/model_training_logs/PD/feature_extraction/from_shards/09-12-26/trained_models/cv_xgb/v_17/exp_params.pkl"
    #path = "/home/a_morelli/models/model_training_logs/PD/representation_extraction/convnext_tiny/10112026_183319/metadata_PD.json"
    #load the exp_params.pkl file and print the keys and values
    with open(path, "rb") as f:
        exp_params = pickle.load(f)
    print("Experiment Parameters:")
    for key, value in exp_params.items():
        print(f"{key}: {value}")
    return

def inspect_columns(): 
    load_path = "/home/a_morelli/datasets/id_lists/final_table_for_matching_splitted_13_7_26_pre_training.parquet" 
    csv_data = pd.read_parquet(load_path)
    columns = csv_data.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(f"Dataframe head:\n{csv_data.head()}")

def inspect_matched_data(): 
    load_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet" 
    csv_data = pd.read_parquet(load_path)
    columns = csv_data.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(f"Dataframe head:\n{csv_data.head()}")
    #get the number of unique_ids in each split, specifying how many are case_control==1 and ==0
    for split in csv_data['split'].unique():
        split_data = csv_data[csv_data['split'] == split]
        unique_ids = split_data['unique_id'].nunique()
        case_control_1 = split_data[split_data['case_control'] == 1]['unique_id'].nunique()
        case_control_0 = split_data[split_data['case_control'] == 0]['unique_id'].nunique()
        diag_1 = split_data[split_data['diag_park_final1_quest'] == 1]['unique_id'].nunique()
        diag_0 = split_data[split_data['diag_park_final1_quest'] == 0]['unique_id'].nunique()
        print(f"Split: {split}")
        print(f"Total unique IDs: {unique_ids}")
        print(f"Case IDs: {case_control_1}")
        print(f"Diagnosis 1 IDs: {diag_1}")
        print(f"Control IDs: {case_control_0}")
        print(f"Diagnosis 0 IDs: {diag_0}")
    specific_id = "A4W2V8A1_0150"
    print(f"Inspecting row for unique_id={specific_id}")
    specific_row = csv_data[csv_data['unique_id'] == specific_id]
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        if not specific_row.empty:
            print(f"Row for unique_id={specific_id}:\n{specific_row}")
    
def inspect_representation_files():
    from src.utils.data_loading.rep_dataloaders import read_table, parse_rep
    from src.utils.data_loading import get_representation_file_path
    model_name = "convencoder_32_all_windows" 
    representation_file_path = get_representation_file_path(model_name)

    df = read_table(representation_file_path)

    #get the size of the file in MB and the size of the dataframe in MB
    file_size = os.path.getsize(representation_file_path) / (1024 *1024)
    df_size = df.memory_usage(deep=True).sum() / (1024 *1024)
    print(f"Representation file size: {file_size:.2f} MB")
    print(f"Representation dataframe size: {df_size:.2f} MB")

    print(f"Columns in the representation dataframe: {df.columns.tolist()}")

    columns_of_interest = ['q', 'modality', 'label', 'split', 'modality_index']

    #get the number of unique subject_ids in each split, specifying how many are case_control==1 and ==0
    for split in df['split'].unique():
        split_data = df[df['split'] == split]
        unique_ids = split_data['subject_id'].nunique()
        case_control_1 = split_data[split_data['label'] == 1]['subject_id'].nunique()
        case_control_0 = split_data[split_data['label'] == 0]['subject_id'].nunique()
        print(f"Split: {split}")
        print(f"Total unique subject IDs: {unique_ids}")
        print(f"Case subject IDs (label==1): {case_control_1}")
        print(f"Control subject IDs (label==0): {case_control_0}")

    #check if representations are the same
    def all_same(s):
        return len(s) > 1 and all(np.array_equal(s.iloc[0], r) for r in s.iloc[1:])

    dup = df.groupby(['subject_id', 'modality'])['rep'].apply(all_same)
    print(f'{dup.mean():.1%} of subject×modality groups have identical reps across all q')
    print(df['modality'].value_counts())   # single letters here = the string case

    def explore(df):
        for col in columns_of_interest:
            if col not in df.columns:
                print(f"--- {col}: not found in DataFrame ---\n")
                continue

            counts = df[col].value_counts(dropna=False)
            print(f"--- {col} ---")
            print(f"Unique values ({df[col].nunique(dropna=False)}): {df[col].unique().tolist()}")
            print(counts.to_string())
            print()

        rep_col = "rep"
        n_check = 5
        cells = df[rep_col].head(n_check)
        for i, cell in enumerate(cells):
            arr = parse_rep(cell)
            id = df.iloc[i]["subject_id"]
            print(f"Row {i}: subject_id: {id}")
            print(f"Row {i}: shape of parsed representation: {arr.shape}")
            print(f"Row {i}: first 5 elements of parsed representation: {arr.flatten()[:5]}")
            print("" + "-" * 40)

        filt_df = df[df['split']=='train']
        first_id = filt_df["subject_id"].iloc[0]
        #first_id = "A5M4D6V9_0910"
        with pd.option_context("display.max_rows", None, "display.max_columns", None):
            print(filt_df[filt_df["subject_id"] == first_id][columns_of_interest])

        with pd.option_context("display.max_rows", None, "display.max_columns", None):
            print(filt_df[filt_df["subject_id"] == first_id]['rep'])

    explore(df)

    #after filtering
    from src.utils.data_loading.rep_dataloaders import meta_getter_from_df, filter_by_questionnaires
    from src.utils.data_loading import questionnaires_to_keep
    from src.utils.data_loading import return_file_paths
    exp_params = {
        'censor_time': 'pre_diagnosis'
    }
    exp_params['list_of_ids_paths'], exp_params['data_folder'], exp_params['grid_dict_path'] = return_file_paths('PD', False, False)
    train_df = pd.read_parquet(exp_params['list_of_ids_paths'])
    check_label_match(train_df,df)
    '''
    get_meta = meta_getter_from_df(train_df, id_col='unique_id')
    df_filtered = filter_by_questionnaires(df, questionnaires_to_keep, get_meta, 
                                                exp_params['censor_time'], train_df=train_df)
    '''
    

    #explore(df_filtered)
    
def inspect_id_shard_files():
    load_path = "/home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_id_to_shard_offsets.csv" 
    csv_data = pd.read_csv(load_path)
    columns = csv_data.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(f"Dataframe head:\n{csv_data.head()}")
    specific_id = "A4W2V8A1_0150"
    print(f"Inspecting row for unique_id={specific_id}")
    specific_row = csv_data[csv_data['unique_id'] == specific_id]
    if not specific_row.empty:
        print(f"Row for unique_id={specific_id}:\n{specific_row}")

def inspect_predictions():
    load_path = "/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_27/all/predictions.csv" 
    csv_data = pd.read_csv(load_path)
    columns = csv_data.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(f"Dataframe head:\n{csv_data.head()}")
    specific_id = "A4W2V8A1_0150"
    print(f"Inspecting row for unique_id={specific_id}")
    specific_row = csv_data[csv_data['unique_id'] == specific_id]
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        if not specific_row.empty:
            print(f"Row for unique_id={specific_id}:\n{specific_row}")
    
def inspect_questionnaire_pattern_file():
    load_path = "/home/a_morelli/datasets/id_lists/ids_to_shards/final_png_whitebg_21_07_26_pattern_info.csv"
    df = pd.read_csv(load_path)
    _show_columns(df)

def inspect_case_dt_file():
    from src.utils.data_loading.absolute_path_helpers import return_dt_path
    load_PD_data_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet"
    path_dt = return_dt_path(load_PD_data_path)
    case_dt_df = pd.read_parquet(path_dt)
    _show_columns(case_dt_df)

def inspect_feature_extraction_results():
    from src.utils.data_loading import load_FE_files
    load_path = load_FE_files("feature", "shards")
    df = pd.read_csv(load_path)
    #drop the rows with modality == number_random
    df = df[df["modality"] != "number_random"]
    _show_columns(df,show_head=False)

def inspect_pattern_df_file():
    load_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet"
    pattern_df_path = return_pattern_df_path(load_path)
    df = pd.read_csv(pattern_df_path)

    _show_columns(df, show_head=False)

    #describe case_dt column
    print(f"Description of the 'case_dt' column:\n{df['case_dt'].describe()}\n")
    #describe num_chunks column

    #get the unique values of the mod column
    print(f"Unique values of the 'mod' column: {df['mod'].unique()}")

    sub = df[df["mod"].isin(["number", "number_random"])]

    # One row per (unique_id, q), one column per mod value
    wide = sub.pivot_table(
        index=["unique_id", "q"],
        columns="mod",
        values="num_chunks",
        aggfunc="first",
    )

    # Pairs where one of the two mod values is missing
    missing = wide[wide[["number", "number_random"]].isna().any(axis=1)]

    # Pairs where both exist but num_chunks differs
    mismatch = wide.dropna()
    mismatch = mismatch[mismatch["number"] != mismatch["number_random"]]

    print(f"{len(wide)} (unique_id, q) pairs checked")
    print(f"{len(missing)} missing a counterpart")
    print(f"{len(mismatch)} with different num_chunks")
    print(mismatch)

    # Fail loudly if you want it as an assertion
    assert mismatch.empty, "num_chunks differs between number and number_random"
    
def inspect_per_step_predictions():
    load_path = "/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_30/evaluation_on_val/all/per_step_predictions.csv" 
    csv_data = pd.read_csv(load_path)
    _show_columns(csv_data, show_head=False)

    #rename the column slot to q
    csv_data = csv_data.rename(columns={"slot": "q"})
    #convert the q column to int and sum 1
    csv_data["q"] = csv_data["q"].astype(int) + 1

    load_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet"
    pattern_df_path = return_pattern_df_path(load_path)
    pattern_df = pd.read_csv(pattern_df_path)

    #get the unique ids in the pattern_df
    unique_ids_pattern_df = pattern_df['unique_id'].unique()
    #select those rows in csv_data and describe the case_dt column
    csv_data_filtered = csv_data[csv_data['unique_id'].isin(unique_ids_pattern_df)]
    print(f"Description of the 'case_dt' column in csv_data_filtered:\n{csv_data_filtered['case_dt'].describe()}\n")

    #merge the case_dt column from pattern_df into csv_data on unique_id and q
    merged_df = pd.merge(csv_data, pattern_df[['unique_id', 'q', 'case_dt']], on=['unique_id', 'q'], how='left')
    #get description of the case_dt column
    print(f"Description of the 'case_dt' column after merging:\n{merged_df['case_dt'].describe()}\n")
    #get the number of rows where case_dt is
    print(f"Number of rows where 'case_dt' is not null: {merged_df['case_dt'].notnull().sum()}")

def inspect_eval_results(path=None, save_to_txt=False):
    if path is None:
        model = 'convnext_tiny'
        version = '42'
        modality = 'X_window+digit_window+text_window'
        split = 'val'
        axis = 'case_dt'
        load_path = os.path.join("/home/a_morelli/models/model_training_logs/PD/", 
                                f"{model}_model_results/checkpoints/v_{version}/", 
                                f"evaluation_on_{split}/{modality}/", 
                                f"posthoc_analysis/axis_{axis}/summary.pkl")
    else:
        load_path = path
    print(f"Loading summary from: {load_path}")

    with open(load_path, "rb") as f:
        summary = pickle.load(f)
    print(f"Summary keys: {summary.keys()}")
    print(f"Summary: {summary}")

    df = pd.DataFrame.from_dict(
        {(h, op): m for h, d in summary.items() for op, m in d.items()},
        orient="index",
    )
    df.index.names = ["horizon", "op"]

    if save_to_txt:
        save_path = os.path.join(os.path.dirname(load_path), "summary.txt")
        with open(save_path, "w") as f:
            f.write(df.round(3).to_string())
        print(f"Summary saved to: {save_path}")
    else:
        print(df.round(3).to_string())

def inspect_unmatched_data():
    path = "/home/a_morelli/datasets/id_lists/final_table_for_matching_splitted_13_7_26_pre_training.parquet"
    df = pd.read_parquet(path)

    _show_columns(df, show_head=False)

    #unique values of the profq2 column
    print(f"Unique values of the 'profq2' column: {df['profq2'].unique()}")
    #unique values of the etudegp column
    print(f"Unique values of the 'etudegp' column: {df['etudegp'].unique()}")
    #unique values of the lateralite column
    print(f"Unique values of the 'lateralite' column: {df['lateralite'].unique()}")
    
def inspect_risk_dt_df():
    from src.utils.data_loading.absolute_path_helpers import return_risk_dt_path
    load_PD_data_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet"
    path_dt = return_risk_dt_path(load_PD_data_path)
    df = pd.read_parquet(path_dt)
    _show_columns(df)

    group_id = df["group"].dropna().sample(1).iloc[0]  # random existing group
    #1079

    risk_cols = [f"risk_dt_dateq{i}" for i in range(1, 14)]
    risk_cols = [c for c in risk_cols if c in df.columns]  # keep only the ones that exist

    subset = df.loc[df["group"].astype(str) == str(group_id), ["group","case_control"] + risk_cols]
    print(subset.to_string(index=False))

# MARK: per_stepanalysis
def _prepare_dt_df(force=True,preds_path="/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_21/per_step_predictions.csv"):
    from src.utils.data_loading import prepare_exclusion_sets_PD, return_file_paths, return_dt_path
    from src.scripts.time_series_analysis import force_case_dt
    import matplotlib.pyplot as plt
    params = {}
    params['list_of_ids_paths'], params['data_folder'], params['grid_dict_path'] = return_file_paths('PD', 
                                                                                                    False, False)
    params["force_case_dt"] = True
    preds_df = pd.read_csv(preds_path)
    if force:
        time_df_path = return_dt_path(params['list_of_ids_paths'])
        time_df = pd.read_parquet(time_df_path)
        df = force_case_dt(preds_df, time_df, params)
    else:
        df = preds_df
    return df

def inspect_individual_curves():
    '''
    Enables to plot prob vs case_dt curves for randomly selected subjects to analyze the shape of the curves
    '''
    from src.utils.data_loading import prepare_exclusion_sets_PD, return_file_paths, return_dt_path
    from src.scripts.time_series_analysis import force_case_dt
    import matplotlib.pyplot as plt
    params = {}
    params['list_of_ids_paths'], params['data_folder'], params['grid_dict_path'] = return_file_paths('PD', 
                                                                                                 False, False)
    params["force_case_dt"] = True
    preds_df = pd.read_csv("/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_21/per_step_predictions.csv")
    time_df_path = return_dt_path(params['list_of_ids_paths'])
    time_df = pd.read_parquet(time_df_path)
    df = force_case_dt(preds_df, time_df, params)


    # One label per id (assumes true_label is constant within an id)
    id_labels = df.groupby('unique_id')['true_label'].first()

    # 5 random ids from each class
    selected = pd.concat([
        id_labels[id_labels == 0].sample(5, random_state=42),
        id_labels[id_labels == 1].sample(5, random_state=42),
    ])

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10.colors

    for color, (uid, label) in zip(colors, selected.items()):
        d = df[df['unique_id'] == uid].sort_values('case_dt')
        ax.plot(
            d['case_dt'], d['probability_1'],
            marker='o', color=color,
            linestyle='-' if label == 1 else '--',
            label=f'{uid} (class {label})',
        )

    ax.set_xlabel('case_dt')
    ax.set_ylabel('probability_1')
    ax.set_ylim(0, 1)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    fig.savefig('/home/a_morelli/vscode_projects/model_training/results/tests/probability_1_vs_case_dt.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

def explore_per_step_subject_curves():
    df = pd.read_parquet("/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet")
    columns = df.columns
    for col in columns:
        print(f"Column: {col}")

    df['group'] = df['unique_id'].str.split('_').str[1]
    #select the first group in the df and print the following columns: unique_id, case_dt_dateq{1..13}, diag_park_final1_quest, case_control
    first_group = df['group'].unique()[0]
    print(f"First group: {first_group}")
    group_df = df[df['group'] == first_group]
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(group_df[['unique_id'] + ['diag_park_final1_quest', 'case_control'] + [f'case_dt_dateq{i}' for i in range(1, 14)] ])

def _plot_slot_dist_by_case_dt(df, n_bins=10, ncols=5, by_class=False, normalize=False,
                              filename="slot_dist_by_case_dt_bin.png", dpi=150):
    """
    Split case_dt into n_bins equal-width bins (min to max) and, for each bin,
    plot the distribution of slot. Saves the figure to `filename`.

    by_class  : if True, show side-by-side bars for true_label 0 and 1
    normalize : if True, show proportions within each bin (and class) instead of counts
    """
    edges = np.linspace(df["case_dt"].min(), df["case_dt"].max(), n_bins + 1)
    bin_idx = pd.cut(df["case_dt"], bins=edges, include_lowest=True, labels=False)
    slots = np.sort(df["slot"].unique())

    nrows = -(-n_bins // ncols)  # ceil division
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 2.8 * nrows),
                             sharex=True, sharey=normalize, squeeze=False)
    axes = axes.ravel()

    def slot_counts(sub):
        c = sub["slot"].value_counts().reindex(slots, fill_value=0)
        return c / c.sum() if normalize and c.sum() > 0 else c

    for i in range(n_bins):
        ax = axes[i]
        df_b = df[bin_idx == i]

        if by_class:
            width = 0.4
            for offset, (lbl, color) in zip((-width / 2, width / 2),
                                            [(0, "steelblue"), (1, "darkorange")]):
                sub = df_b[df_b["true_label"] == lbl]
                ax.bar(slots + offset, slot_counts(sub).values, width=width,
                       color=color, label=f"class {lbl} (n={len(sub)})")
            ax.legend(fontsize=7)
        else:
            ax.bar(slots, slot_counts(df_b).values, color="steelblue")

        ax.set_title(f"case_dt {edges[i]:.4g} – {edges[i + 1]:.4g}\n(n={len(df_b)})", fontsize=9)
        ax.set_xticks(slots)
        ax.tick_params(axis="x", labelsize=7)

    # Hide unused panels
    for ax in axes[n_bins:]:
        ax.set_visible(False)

    fig.supxlabel("slot")
    fig.supylabel("proportion" if normalize else "count")
    fig.suptitle("Distribution of slot per case_dt bin", fontsize=14)
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return filename

def _plot_dt_dist_by_slot(df, normalize=False,
                          filename="case_dt_by_slot_and_class.png"):
    slots = sorted(df["slot"].unique())
    ncols = 4
    nrows = -(-len(slots) // ncols)  # ceil division

    # Same bin edges for every slot so panels are comparable
    bins = np.linspace(df["case_dt"].min(), df["case_dt"].max(), 31)

    classes = [(0, "steelblue"), (1, "darkorange")]

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows),
                             sharex=True, sharey=normalize)
    axes = axes.ravel()

    for ax, s in zip(axes, slots):
        df_s = df[df["slot"] == s]
        for lbl, color in classes:
            d = df_s.loc[df_s["true_label"] == lbl, "case_dt"].dropna()
            weights = np.full(len(d), 1 / len(d)) if normalize and len(d) > 0 else None
            ax.hist(d, bins=bins, weights=weights, alpha=0.6, color=color,
                    label=f"class {lbl} (n={len(d)})")
        ax.set_title(f"Slot {s}")
        ax.legend(fontsize=8)

    # Hide unused panels
    for ax in axes[len(slots):]:
        ax.set_visible(False)

    fig.supxlabel("case_dt")
    fig.supylabel("proportion within class" if normalize else "count")
    fig.suptitle("Distribution of case_dt by slot and class"
                 + (" (normalized)" if normalize else ""), fontsize=14)
    fig.tight_layout()

    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)

def class_distrib_per_questionnaire(force=True):
    print("Force case_dt:", force)
    save_path = "/home/a_morelli/vscode_projects/model_training/src/tests/out"
    df = _prepare_dt_df(force=force)
    df['group'] = df['unique_id'].str.split('_').str[1]
    suffix=''
    if not force:
        suffix='_no_force'
    #check that rows which share group and slot have the same case_dt value, except for NaN values
    df_check = df.dropna(subset=['case_dt'])
    grouped = df_check.groupby(['group', 'slot'])['case_dt']
    inconsistent = grouped.nunique().reset_index()
    inconsistent = inconsistent[inconsistent['case_dt'] > 1]
    if not inconsistent.empty:
        print("Inconsistent case_dt values found for the following group-slot combinations:")
        #print(inconsistent)
    else:
        print("All group-slot combinations have consistent case_dt values.")
    
    # Comparing the time distribution within each wave (slot)
    print("Comparing the time distribution within each wave (slot):")
    print(df.groupby("true_label")["case_dt"].describe())
    print(df.groupby(["slot", "true_label"])["case_dt"].mean().unstack())

    #split column properties
    print("Slot column properties:")
    print(df.groupby("unique_id")["slot"].nunique().describe() )  # 1 split per subject → nested; >1 → crossed
    print("Cross-tabulation of slot and true_label:")
    print(pd.crosstab(df["slot"], df["true_label"], normalize="columns"))
    print(df.groupby("slot")["case_dt"].describe())

    #get the unique values of th slot column
    unique_slots = df["slot"].unique()
    print(f"Unique values of slot column: {unique_slots}")
    #get per questionnaire class counts
    counts = (
        df.groupby("slot")["true_label"]
        .value_counts()
        .unstack(fill_value=0)
        .rename(columns={0: "n_class_0", 1: "n_class_1"})
    )
    counts["total"] = counts["n_class_0"] + counts["n_class_1"]
    counts["pct_class_1"] = counts["n_class_1"] / counts["total"]
    print(counts)

    #plot q distribution per interval
    _plot_slot_dist_by_case_dt(df,n_bins=10,by_class=True, normalize=True, 
                               filename=os.path.join(save_path, "slot_dist_by_case_dt_bin" + suffix + ".png"))

    #plot distribution of case_dt in each slot class
    _plot_dt_dist_by_slot(df, normalize=True, filename=os.path.join(save_path, "dt_dist_by_slot" + suffix + ".png"))

def check_lastq_vs_first_non_0():
    '''
    for each unique id gets the value of the last available questionnaire after pre_diagnosis censoring
    and the value of the last case_dt<0 available after all_matching
    '''
    from src.utils.data_loading import return_file_paths, return_dt_path

    load_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet" 
    train_df = pd.read_parquet(load_path)

    #create the group column
    train_df['group'] = train_df['unique_id'].str.split('_').str[1]
    #check last_avail_q is the same for all rows in the same group
    last_avail_q_per_group = train_df.groupby('group')['last_avail_q'].nunique()
    if (last_avail_q_per_group > 1).any():
        print("Warning: last_avail_q is not the same for all rows in the same group")
        print(last_avail_q_per_group[last_avail_q_per_group > 1])
    #get the min and max of last_avail_q 
    min_last_avail_q = train_df['last_avail_q'].min()
    max_last_avail_q = train_df['last_avail_q'].max()
    print(f"Min last_avail_q: {min_last_avail_q}, Max last_last_avail_q: {max_last_avail_q}")

    #drop the case_dt columns
    qs = np.arange(1, 14)
    case_dt_cols = [f"case_dt_dateq{i}" for i in qs]    
    train_df = train_df.drop(columns=case_dt_cols)

    def simple_questionnaires_to_keep(df, censor_time="all_matched"):
        # (n_subjects, 13) boolean matrices
        case_grid = np.array([list(s) for s in df['case_grid_pattern']]) == '1'
        case_pat  = np.array([list(s) for s in df['case_pattern']]) != '0'
        keep = case_grid & case_pat

        last_valid = np.where(df['rempli_seulq12'].eq(0), 11, 13)

        if censor_time == 'all_matched':
            limit = last_valid
        elif censor_time == 'pre_diagnosis':
            last_q = pd.to_numeric(df['last_avail_q']).fillna(13).to_numpy()
            limit = np.minimum(last_q, last_valid)
        else:
            raise ValueError(f"Unknown censor_time: {censor_time}")

        qs = np.arange(1, 14)
        keep &= qs <= limit[:, None]          # drop questionnaires past the cutoff

        return pd.Series([qs[row].tolist() for row in keep], index=df['unique_id'])

    train_df['q_to_keep_all'] = simple_questionnaires_to_keep(train_df, censor_time="all_matched").values
    train_df['q_to_keep_pre'] = simple_questionnaires_to_keep(train_df, censor_time="pre_diagnosis").values

    time_df = pd.read_parquet(return_dt_path(load_path))

    def last_valid_q(train_df, df_t, q_col, id_col='unique_id'):
        qs = np.arange(1, 14)
        cols = [f"case_dt_dateq{i}" for i in qs]

        # (n_subjects, 13) boolean matrices, one column per questionnaire
        in_list = np.array([np.isin(qs, l) for l in train_df[q_col]])
        grid    = np.array([list(s) for s in train_df['grid_pattern']]) == '1'
        # line df_t up with train_df's row order by id
        dates   = df_t.set_index(id_col).reindex(train_df[id_col])[cols].to_numpy(dtype=float)

        mask = in_list & grid & (dates < 0)          # NaN < 0 is False, so missing dates are excluded

        has_any  = mask.any(axis=1)
        last_idx = 12 - np.argmax(mask[:, ::-1], axis=1)   # last True in each row
        last_q    = np.where(has_any, last_idx + 1, np.nan)
        last_date = np.where(has_any, dates[np.arange(len(dates)), last_idx], np.nan)
        return last_q, last_date

    for suffix in ['all', 'pre']:
        q, d = last_valid_q(train_df, time_df, f'q_to_keep_{suffix}')
        train_df[f'last_q_{suffix}']    = q   # questionnaire number (1–13), NaN if none qualifies
        train_df[f'last_date_{suffix}'] = d   # its case_dt_dateq value

    train_df = train_df[train_df['split']=='val']

    a, p = train_df['last_q_all'], train_df['last_q_pre']

    summary = pd.Series({
        'all > pre':                       (a > p).sum(),
        'all == pre':                      (a == p).sum(),
        'all < pre  (should be 0)':        (a < p).sum(),
        'only pre missing':                (a.notna() & p.isna()).sum(),
        'only all missing (should be 0)':  (a.isna() & p.notna()).sum(),
        'both missing':                    (a.isna() & p.isna()).sum(),
    })
    print(pd.DataFrame({'n': summary, '%': (summary / len(train_df) * 100).round(1)}))

    # intuition check: fails loudly and lists the offending ids if it's ever violated
    bad = (a < p) | (a.isna() & p.notna())
    assert not bad.any(), train_df.loc[bad, ['unique_id', 'last_q_all', 'last_q_pre']]

    # how big the gap is when they differ
    print((a - p)[a > p].value_counts().sort_index())
    ids_all_gt_pre = train_df.loc[a > p, 'unique_id'].tolist()
    
    # what changes wr to the ones being executed
    #load b and f from the csv files and compare them
    def load_run(path):
        return pd.read_csv(path, index_col='unique_id', dtype={'unique_id': str})
    path_run="/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_27/reproducibility"
    run_b = load_run(os.path.join(path_run, f"run_b.csv"))
    run_c = load_run(os.path.join(path_run, f"run_c.csv"))

    def differing_ids(a, b, tol=1e-3):
        cols = [c for c in a.columns if c.startswith('probability_')]
        j = a[cols].join(b[cols], lsuffix='_a', rsuffix='_b', how='outer')
        only = j.index[j.isna().any(axis=1)]                       # in one run only
        j = j.dropna()
        d = pd.Series(np.abs(j[[c + '_a' for c in cols]].values
                            - j[[c + '_b' for c in cols]].values).max(1), index=j.index)
        diff = d[d > tol].sort_values(ascending=False)
        return diff, list(only)

    diff, only = differing_ids(run_b, run_c, tol=1e-3)
    print(len(diff), 'ids differ by >1e-3;', len(only), 'ids in only one run')
    diff_ids = diff.index.tolist()          # the unique_ids, largest difference first

    #check how many of the diff_ids and the  ids_all_gt_pre are in common
    common_ids = set(diff_ids) & set(ids_all_gt_pre)
    print(f"{len(common_ids)} of the differing ids are also in the ids_all_gt_pre list")
    #get the unique_ids that are in diff_ids but not in ids_all_gt_pre
    diff_not_in_all_gt_pre = set(diff_ids) - set(ids_all_gt_pre)
    print(f"{len(diff_not_in_all_gt_pre)} of the differing ids are NOT in the ids_all_gt_pre list")
    #show one at random from the diff_not_in_all_gt_pre list with the following columns: 'unique_id', 'last_q_all', 'last_q_pre',
    #'case_grid_pattern', 'case_pattern', 'grid_pattern', q_to_keep_all', 'q_to_keep_pre'
    columns = ['unique_id','last_avail_q','diag_park_final1_quest', 'last_date_all', 'last_q_all', 'last_q_pre', 'case_grid_pattern', 'case_pattern', 'grid_pattern',
               'q_to_keep_all', 'q_to_keep_pre']
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        if len(diff_not_in_all_gt_pre) > 0:
            random_id = 'A9R7J8A1_0525' #np.random.choice(list(diff_not_in_all_gt_pre))
            print(f"Random id from differing ids NOT in ids_all_gt_pre: {random_id}")
            print(train_df.loc[train_df['unique_id'] == random_id, columns])
        else:
            print("No differing ids found that are not in the ids_all_gt_pre list.")


    path_model = "/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_27/all/per_step_predictions.csv"
    per_step_df = pd.read_csv(path_model)
    per_step_df['group'] = per_step_df['unique_id'].str.split('_').str[1]
    per_step_df_filtered = per_step_df[per_step_df['unique_id']==random_id]
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(f"Per-step predictions for random id {random_id}:\n{per_step_df_filtered}")

    selected_group = random_id.split('_')[1]
    #find the id of the element with case_control==1 in the same group as the random_id
    case_control_id = train_df[(train_df['group']==selected_group) & (train_df['case_control']==1)]['unique_id'].values[0]
    print(f"ID of the element with case_control==1 in the same group as {random_id}: {case_control_id}")
    per_step_df_filtered_case_control = per_step_df[per_step_df['unique_id']==case_control_id]
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(f"Per-step predictions for case_control id {case_control_id}:\n{per_step_df_filtered_case_control}")
    # problem with this, A9R7J8A1_0525
    #last avail q is always <=12


# MARK: test dataloaders
def test_csv_loader():
    from src.utils.data_loading import prepare_exclusion_sets_PD, prepare_rep_dataloaders, get_representation_file_path, return_file_paths
    from src.scripts.train_PD_model import _build_view_groups
    from src.utils.training_utils import get_input_modality
    from src.utils.visualization import debug_print_batch_meta
    exp_params = {
        'censor_time': 'all_matched',
        'class_col': 'diag_park_final1_quest',
        'data_modality': get_input_modality('window_3x_2d_1t'),
        'grouped': False,
    }
    exp_params['list_of_ids_paths'], exp_params['data_folder'], exp_params['grid_dict_path'] = return_file_paths('PD', False, False)

    #exclusion_set, val_exclusion_set, counts = prepare_exclusion_sets_PD(exp_params,verbose=False,class_col=exp_params['class_col'])
    train_df = pd.read_parquet(exp_params['list_of_ids_paths'])

    model_name = "convnext_tiny_window_321"
    repr_file_path = get_representation_file_path(model_name)
    
    view_groups = _build_view_groups(exp_params['data_modality']) 
    if repr_file_path is not None:
        loaders = prepare_rep_dataloaders(repr_file_path, train_df, exp_params, 
                                            view_groups, batch_size=exp_params.get('batch_size', 16), num_workers=4)
        train_loader = loaders['train']
        val_loader = loaders['val']
    

    batch = next(iter(train_loader))              # one batch
    debug_print_batch_meta_this(batch, subject_ids=None, slot_to_q=None, max_subjects=None)
    
    for i, batch in enumerate(train_loader):      # all batches
        seq, label = batch[0], batch[1]
        print(i, type(seq), getattr(seq, 'shape', None), label)
        if i == 2:
            break

# MARK: test xai
def inspect_xai_cache():
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    r = pd.read_csv('/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_27/xai_results_pre/cache/recomputed.csv')
    d = r['csv_vs_cache_maxdiff']
    print(d.describe(percentiles=[.5, .75, .9, .95, .99]))         # mostly tiny (precision) or large?
    print(r.groupby(pd.qcut(r['T'], 5, duplicates='drop'))['csv_vs_cache_maxdiff']
        .agg(['median', lambda x: (x > 1e-3).mean()]))           # depends on sequence length?
    print(r.groupby((r['csv_prob_1'] - 0.5).abs().round(1))['csv_vs_cache_maxdiff'].median())  # only uncertain ones?
    print('corr', r[['rprob_1', 'csv_prob_1']].corr().iloc[0, 1],
        'AUC now', roc_auc_score(r['label'], r['rprob_1']),
        'AUC csv', roc_auc_score(r['label'], r['csv_prob_1']))

# MARK: test questionnaire patterns
def compare_case_control_patterns(split='train', return_df=False):

    from src.utils.data_loading import return_file_paths, return_dt_path
    from src.utils.data_loading.rep_dataloaders import read_table, parse_rep
    from src.utils.data_loading import get_representation_file_path

    #load repr file
    model_name = "convnext_tiny_window_321" 
    representation_file_path = get_representation_file_path(model_name)
    repr_df = read_table(representation_file_path)
    repr_df=repr_df[repr_df['split']==split]
    repr_df['group'] = repr_df['subject_id'].str.split('_').str[1]
    #convert q column to int
    repr_df['q'] = repr_df['q'].astype(int)
    
    load_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet" 
    load_repr_path = ""
    train_df = pd.read_parquet(load_path)
    train_df = train_df[train_df['split']==split]

    #create the group column
    train_df['group'] = train_df['unique_id'].str.split('_').str[1]
    #check last_avail_q is the same for all rows in the same group
    last_avail_q_per_group = train_df.groupby('group')['last_avail_q'].nunique()
    if (last_avail_q_per_group > 1).any():
        print("Warning: last_avail_q is not the same for all rows in the same group")
        print(last_avail_q_per_group[last_avail_q_per_group > 1])
    #get the min and max of last_avail_q 
    min_last_avail_q = train_df['last_avail_q'].min()
    max_last_avail_q = train_df['last_avail_q'].max()
    print(f"Min last_avail_q: {min_last_avail_q}, Max last_last_avail_q: {max_last_avail_q}")

    #drop the case_dt columns
    qs = np.arange(1, 14)
    case_dt_cols = [f"case_dt_dateq{i}" for i in qs]    
    train_df = train_df.drop(columns=case_dt_cols)

    def simple_questionnaires_to_keep(df, censor_time="all_matched"):
        # (n_subjects, 13) boolean matrices
        case_grid = np.array([list(s) for s in df['case_grid_pattern']]) == '1'
        case_pat  = np.array([list(s) for s in df['case_pattern']]) != '0'
        keep = case_grid & case_pat

        last_valid = np.where(df['rempli_seulq12'].eq(0), 11, 13)

        if censor_time == 'all_matched':
            limit = last_valid
        elif censor_time == 'pre_diagnosis':
            last_q = pd.to_numeric(df['last_avail_q']).fillna(13).to_numpy()
            limit = np.minimum(last_q, last_valid)
        else:
            raise ValueError(f"Unknown censor_time: {censor_time}")

        qs = np.arange(1, 14)
        keep &= qs <= limit[:, None]          # drop questionnaires past the cutoff

        return pd.Series([qs[row].tolist() for row in keep], index=df['unique_id'])

    train_df['q_to_keep_all'] = simple_questionnaires_to_keep(train_df, censor_time="all_matched").values
    train_df['q_to_keep_pre'] = simple_questionnaires_to_keep(train_df, censor_time="pre_diagnosis").values

    time_df = pd.read_parquet(return_dt_path(load_path))

    def last_valid_q(train_df, df_t, q_col, id_col='unique_id'):
        qs = np.arange(1, 14)
        cols = [f"case_dt_dateq{i}" for i in qs]

        # (n_subjects, 13) boolean matrices, one column per questionnaire
        in_list = np.array([np.isin(qs, l) for l in train_df[q_col]])
        grid    = np.array([list(s) for s in train_df['grid_pattern']]) == '1'
        # line df_t up with train_df's row order by id
        dates   = df_t.set_index(id_col).reindex(train_df[id_col])[cols].to_numpy(dtype=float)

        mask = in_list & grid & (dates < 0)          # NaN < 0 is False, so missing dates are excluded

        has_any  = mask.any(axis=1)
        last_idx = 12 - np.argmax(mask[:, ::-1], axis=1)   # last True in each row
        last_q    = np.where(has_any, last_idx + 1, np.nan)
        last_date = np.where(has_any, dates[np.arange(len(dates)), last_idx], np.nan)
        return last_q, last_date

    for suffix in ['all', 'pre']:
        q, d = last_valid_q(train_df, time_df, f'q_to_keep_{suffix}')
        train_df[f'last_q_{suffix}']    = q   # questionnaire number (1–13), NaN if none qualifies
        train_df[f'last_date_{suffix}'] = d   # its case_dt_dateq value

    def filter(repr_df, train_df,suffix="pre"):
        #get the data type of the elements in the lists in the q_to_keep_{suffix} column and of the q column in repr_df
        print(f"Data type of q_to_keep_{suffix} in train_df: {train_df[f'q_to_keep_{suffix}'].apply(lambda x: type(x[0]) if isinstance(x, list) and len(x) > 0 else None).unique()}")
        print(f"Data type of q in repr_df: {repr_df['q'].apply(lambda x: type(x)).unique()}")
        
        keep = dict(zip(train_df['unique_id'], train_df[f'q_to_keep_{suffix}'].map(set)))

        mask = [q in keep.get(sid, ()) for sid, q in zip(repr_df['subject_id'], repr_df['q'])]
        repr_df_filtered = repr_df[mask]
        return repr_df_filtered

    #keep only one row per modality for rows that share the same subject_id and q in repr_df
    print("Before filtering, repr_df has", len(repr_df), "rows")
    repr_df = repr_df.sort_values('modality').drop_duplicates(subset=['subject_id', 'q'], keep='first')
    print("After dropping duplicates, repr_df has", len(repr_df), "rows")

    pre_repr_df = filter(repr_df, train_df, suffix="pre")
    all_repr_df = filter(repr_df, train_df, suffix="all")
    print(len(repr_df), "rows in repr_df")
    print(len(train_df), "rows in train_df")
    print(len(pre_repr_df), "rows in pre_repr_df")
    print(len(all_repr_df), "rows in all_repr_df")

    if return_df:
        return pre_repr_df, all_repr_df

    def plot_label_counts_by_q(
        pre_repr_df: pd.DataFrame,
        out_dir,
        id_col: str = 'subject_id',
        group_col: str = 'group',
        q_col: str = 'q',
        label_col: str = 'label',
        group_size: int = 10,
        q_values=range(1, 14),
        prefix: str = '',
        fmt: str = 'png',
        dpi: int = 200,
        show: bool = False,
    ):
        """
        Compute per-group and per-(group, q) label counts and save two figures:
        1) distribution of n_neg_at_q for groups with n_pos_at_q == 0, per q
        2) distribution of group_size - n_neg_at_q for groups with n_pos_at_q > 0, per q

        Returns
        -------
        group_stats : DataFrame  [group, n_ids, n_pos_ids, n_neg_ids]
        gq          : DataFrame  [group, q, n_neg_at_q, n_pos_at_q, + group_stats cols]
        paths       : dict with the saved figure paths

        from pathlib import Path
        """
        from pathlib import Path
        import seaborn as sns

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pre_repr_df

        # ---- Group-level counts ----
        group_stats = (
            df.groupby([group_col, label_col])[id_col].nunique()
            .unstack(label_col, fill_value=0)
            .reindex(columns=[0, 1], fill_value=0)
            .rename(columns={0: 'n_neg_ids', 1: 'n_pos_ids'})
        )
        group_stats['n_ids'] = df.groupby(group_col)[id_col].nunique()
        group_stats = group_stats[['n_ids', 'n_pos_ids', 'n_neg_ids']].reset_index()
        print(f"Group-level counts:\n{group_stats.head()}")
        group_stats.columns.name = None

        # ---- (group, q)-level counts ----
        gq = (
            df.groupby([group_col, q_col, label_col])[id_col].nunique()
            .unstack(label_col, fill_value=0)
            .reindex(columns=[0, 1], fill_value=0)
            .rename(columns={0: 'n_neg_at_q', 1: 'n_pos_at_q'})
            .reset_index()
        )
        gq.columns.name = None
        gq = gq.merge(group_stats, on=group_col, how='left')

        # ---- Plot data ----
        no_pos = gq[gq['n_pos_at_q'] == 0]
        has_pos = gq[gq['n_pos_at_q'] > 0].assign(
            complement_neg=lambda d: group_size - d['n_neg_at_q']
        )

        q_order = list(q_values)
        panels = {
            'neg_count_no_pos_groups': (
                no_pos, 'n_neg_at_q',
                f'Groups with NO label-1 ids at {q_col}: # label-0 ids',
                '# label-0 ids',
            ),
            'complement_neg_pos_groups': (
                has_pos, 'complement_neg',
                f'Groups with ≥1 label-1 id at {q_col}: {group_size} − # label-0 ids',
                f'{group_size} − # label-0 ids',
            ),
        }

        paths = {}
        for name, (data, y, title, ylabel) in panels.items():
            fig, ax = plt.subplots(figsize=(12, 5))
            if not data.empty:
                sns.boxplot(data=data, x=q_col, y=y, order=q_order,
                            color='lightgray', showfliers=False, ax=ax)
                sns.stripplot(data=data, x=q_col, y=y, order=q_order,
                            size=3, alpha=0.5, jitter=0.25, ax=ax)
            n_groups = data.groupby(q_col).size().reindex(q_order, fill_value=0)
            ax.set_xticks(range(len(q_order)))
            ax.set_xticklabels([f'{q}\n(n={n_groups[q]})' for q in q_order])
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xlabel(f'{q_col}  (n = number of groups)')
            fig.tight_layout()

            path = out_dir / f'{prefix}{name}.{fmt}'
            fig.savefig(path, dpi=dpi, bbox_inches='tight')
            paths[name] = path
            if show:
                plt.show()
            plt.close(fig)

        return group_stats, gq, paths

    group_stats, gq, paths = plot_label_counts_by_q(
        pre_repr_df,
        out_dir='/home/a_morelli/vscode_projects/model_training/src/tests',
        prefix=f'pre_{split}_',
    )
    group_stats, gq, paths = plot_label_counts_by_q(
            all_repr_df,
            out_dir='/home/a_morelli/vscode_projects/model_training/src/tests',
            prefix=f'all_{split}_',
        )

def predict_from_pattern():
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
    pre_df_train, _ = compare_case_control_patterns(split='train', return_df=True)
    pre_df_val, _ = compare_case_control_patterns(split='val', return_df=True)

    Q_VALUES = list(range(1, 14))  # q can be 1..13

    def build_q_matrix(df, subject_col="subject_id", q_col="q", label_col="label", q_values=Q_VALUES):
        """
        Returns a wide df: one row per subject, columns q_1..q_13 (1 if present, 0 otherwise) + label.
        Always produces the same columns in the same order, so train and val line up
        even if some q never appears in one of them.
        """
        df = df[[subject_col, q_col, label_col]].dropna(subset=[subject_col, q_col])
        df = df.assign(**{q_col: df[q_col].astype(int)})

        unexpected = set(df[q_col].unique()) - set(q_values)
        if unexpected:
            print(f"Warning: ignoring unexpected q values: {sorted(unexpected)}")
            df = df[df[q_col].isin(q_values)]

        # Presence matrix (duplicates of the same q count once)
        X = (
            pd.crosstab(df[subject_col], df[q_col])
            .reindex(columns=q_values, fill_value=0)
            .clip(upper=1)
            .astype(int)
        )
        X.columns = [f"q_{q}" for q in q_values]

        # One label per subject; warn if a subject has conflicting labels
        n_labels = df.groupby(subject_col)[label_col].nunique()
        conflicting = n_labels[n_labels > 1]
        if len(conflicting):
            print(f"Warning: {len(conflicting)} subjects have more than one label; using the most frequent.")
        y = df.groupby(subject_col)[label_col].agg(lambda s: s.mode().iloc[0])

        wide = X.join(y.rename("label"))
        return wide.reset_index()

    def train_and_evaluate(train_df, val_df, model="rf", subject_col="subject_id",
                        q_col="q", label_col="label", random_state=42):
        """
        Builds the q-pattern matrices for train and val, fits a model on train,
        and reports metrics on val. Returns (fitted_model, train_wide, val_wide, val_predictions).
        model: "logreg", "rf", or any sklearn classifier instance.
        """
        train_wide = build_q_matrix(train_df, subject_col, q_col, label_col)
        val_wide = build_q_matrix(val_df, subject_col, q_col, label_col)

        feature_cols = [f"q_{q}" for q in Q_VALUES]
        X_train, y_train = train_wide[feature_cols], train_wide["label"]
        X_val, y_val = val_wide[feature_cols], val_wide["label"]

        overlap = set(train_wide[subject_col]) & set(val_wide[subject_col])
        if overlap:
            print(f"Warning: {len(overlap)} subjects appear in both train and val (possible leakage).")

        if model == "logreg":
            clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        elif model == "rf":
            clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                        class_weight="balanced", random_state=random_state, n_jobs=-1)
        else:
            clf = model  # custom sklearn estimator

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)

        print(f"Train subjects: {len(train_wide)} | Val subjects: {len(val_wide)}")
        print(f"Val accuracy: {accuracy_score(y_val, y_pred):.3f}")
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X_val)
            try:
                if len(clf.classes_) == 2:
                    print(f"Val ROC AUC: {roc_auc_score(y_val, proba[:, 1]):.3f}")
                else:
                    print(f"Val ROC AUC (OvR macro): "
                        f"{roc_auc_score(y_val, proba, multi_class='ovr', labels=clf.classes_):.3f}")
            except ValueError as e:
                print(f"ROC AUC not computed: {e}")
        print(classification_report(y_val, y_pred, zero_division=0))
        print("Confusion matrix (rows = true, cols = predicted):")
        print(pd.DataFrame(confusion_matrix(y_val, y_pred, labels=clf.classes_),
                        index=clf.classes_, columns=clf.classes_))

        # Which q's matter most
        if hasattr(clf, "coef_") and clf.coef_.shape[0] == 1:
            imp = pd.Series(clf.coef_[0], index=feature_cols, name="logreg_coef")
        elif hasattr(clf, "feature_importances_"):
            imp = pd.Series(clf.feature_importances_, index=feature_cols, name="importance")
        else:
            imp = None
        if imp is not None:
            print("\nFeature effects:")
            print(imp.sort_values(key=np.abs, ascending=False).round(3).to_string())

        val_out = val_wide[[subject_col, "label"]].assign(pred=y_pred)
        return clf, train_wide, val_wide, val_out

    train_and_evaluate(pre_df_train, pre_df_val, model="rf")


def predict_from_pattern_w_modalities(filter=None,how='rep',w_counts=False, check=False):
    '''
    with how==rep i set the missings from the representation file
    with how!=rep i set the missings from the counts in the original dataframe 
    with w_counts==True i add the counts of each modality to the features not only the missingness
    '''
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
    from src.utils.data_loading.rep_dataloaders import read_table, parse_rep
    from src.utils.data_loading import get_representation_file_path

    mappa = {
        'X': 'X_window',
        'digit': 'digit_window',
        'text': 'text_window',
    }
    
    pre_df_train, _ = compare_case_control_patterns(split='train', return_df=True)
    pre_df_val, _ = compare_case_control_patterns(split='val', return_df=True)

    model_name = "convnext_tiny_window_321" 
    representation_file_path = get_representation_file_path(model_name)
    repr_df = read_table(representation_file_path)
    df_dict = {}
    for split in ['train', 'val']:
        df=repr_df[repr_df['split']==split].copy()
        df['group'] = df['subject_id'].str.split('_').str[1]
        #convert q column to int
        df['q'] = df['q'].astype(int)
        df_dict[split] = df.copy()

    load_path = "/home/a_morelli/datasets/id_lists/PD_training_set_20_07_26.parquet" 
    load_repr_path = ""
    all_df = pd.read_parquet(load_path)
    all_df = all_df.rename(columns={'unique_id': 'subject_id'})
    #rename each q_{X}_num_{mod} column to q_{X}_num_{mappa[mod]} 
    for mod in mappa:
        for q in range(1, 14):
            old_col = f'q_{q}_num_{mod}'
            new_col = f'q_{q}_num_{mappa[mod]}'
            if old_col in all_df.columns:
                all_df = all_df.rename(columns={old_col: new_col})
            else:
                print(f"Warning: {old_col} not found in all_df columns")

    def get_modality_availability(df):
        """
        Returns a dict of dicts: {subject_id: {q: {modality: True/False}}}
        indicating whether each modality is available for each subject and q.
        """
        ct = pd.crosstab([df['subject_id'], df['q']], df['modality']) > 0
        return ct.to_dict(orient='index')

    availability_dict = {}
    availability_dict['train'] = get_modality_availability(df_dict['train'])
    availability_dict['val'] = get_modality_availability(df_dict['val'])
    #show an example of the availability_dict for the first 5 subjects in train
    print("Example of modality availability for the first 5 subjects in train:")
    for i, (key, value) in enumerate(availability_dict['train'].items()):
        if i >= 20:
            break
        print(f"Subject {key}: {value}")


    Q_VALUES = list(range(1, 14))  # q can be 1..13
    
    def build_q_matrix(df, availability=None, subject_col="subject_id", q_col="q", 
                       label_col="label", q_values=Q_VALUES):
        """
        Returns a wide df: one row per subject, columns q_1..q_13 (1 if present, 0 otherwise) + label.
        Always produces the same columns in the same order, so train and val line up
        even if some q never appears in one of them.
        """
        df = df[[subject_col, q_col, label_col]].dropna(subset=[subject_col, q_col])
        df = df.assign(**{q_col: df[q_col].astype(int)})

        unexpected = set(df[q_col].unique()) - set(q_values)
        if unexpected:
            print(f"Warning: ignoring unexpected q values: {sorted(unexpected)}")
            df = df[df[q_col].isin(q_values)]

        # Presence matrix (duplicates of the same q count once)
        X = (
            pd.crosstab(df[subject_col], df[q_col])
            .reindex(columns=q_values, fill_value=0)
            .clip(upper=1)
            .astype(int)
        )
        X.columns = [f"q_{q}" for q in q_values]

        # One label per subject; warn if a subject has conflicting labels
        n_labels = df.groupby(subject_col)[label_col].nunique()
        conflicting = n_labels[n_labels > 1]
        if len(conflicting):
            print(f"Warning: {len(conflicting)} subjects have more than one label; using the most frequent.")
        y = df.groupby(subject_col)[label_col].agg(lambda s: s.mode().iloc[0])

        wide = X.join(y.rename("label"))
        df2 = wide.reset_index().copy()  # make a copy to avoid SettingWithCopyWarning
        del wide

        #merge with modality availability

        # 1. Build a (subject_id, q) x modality table from the dict
        avail = pd.DataFrame.from_dict(availability, orient='index')
        avail.index = pd.MultiIndex.from_tuples(avail.index, names=['subject_id', 'q'])

        # 2. Move q into the columns -> one row per subject
        wide = avail.unstack('q', fill_value=False)
        wide.columns = [f'q_{q}_{mod}' for mod, q in wide.columns]

        # 3. Make sure every q_X x modality column exists, even combos that never occur
        qs = [c[2:] for c in df2.columns if c.startswith('q_')]
        mods = avail.columns
        new_cols = [f'q_{q}_{m}' for q in qs for m in mods]
        wide = wide.reindex(columns=new_cols, fill_value=False)

        # 4. Merge and convert to 0/1 (subjects missing from df get 0s)
        df2 = df2.merge(wide, left_on='subject_id', right_index=True, how='left')
        df2[new_cols] = df2[new_cols].fillna(False).astype(int)

        # 5. (Optional) Set q_X_mod to 0 wherever q_X is 0
        feature_cols = []
        for q in qs:
            for m in mods:
                df2[f'q_{q}_{m}'] *= df2[f'q_{q}']
                feature_cols.append(f'q_{q}_{m}')
            #drop the original q_X columns if desired
            df2 = df2.drop(columns=[f'q_{q}'])

        if w_counts or how!='rep':
            num_cols = [f'q_{q}_num_{m}' for q in qs for m in mods]
            num_cols = [c for c in num_cols if c in all_df.columns]   # skip combos all_df doesn't have

            # Align all_df to df2's rows by subject_id
            nums = df2[['subject_id']].merge(
                all_df[['subject_id'] + num_cols], on='subject_id', how='left'
            )
            nums.index = df2.index

            for q in qs:
                for m in mods:
                    flag_col = f'q_{q}_{m}'
                    num_col = f'q_{q}_num_{m}'
                    if num_col not in nums:
                        print(f"Warning: {num_col} not found in all_df; skipping count update for {flag_col}")
                        continue
                    num = nums[num_col].fillna(0)
                    if how!='rep' and not w_counts:
                        df2[flag_col] = np.where((df2[flag_col] == 1) & (num > 0), 1, 0)
                    else:
                        df2[flag_col] = np.where((df2[flag_col] == 1) & (num > 0), num, 0)
                    #drop the num column from df2 to avoid confusion
                    if num_col in df2.columns:
                        df2 = df2.drop(columns=[num_col])
        if filter is not None:
            #keep only the columns that contain one of the strings in filter
            feature_cols = [c for c in feature_cols if any(f in c for f in filter)]
            #df2 = df2[feature_cols]

        #show first 5 rows of df2
        #print("First 5 rows of the q-pattern matrix:")
        #with pd.option_context('display.max_rows', None, 'display.max_columns', None):
         #   print(df2.head())   

        return df2, feature_cols

    def train_and_evaluate(train_df, val_df, availability_dict, model="rf", subject_col="subject_id",
                            q_col="q", label_col="label", random_state=42):
        """
        Builds the q-pattern matrices for train and val, fits a model on train,
        and reports metrics on val. Returns (fitted_model, train_wide, val_wide, val_predictions).
        model: "logreg", "rf", or any sklearn classifier instance.
        availability_dict: A dictionary mapping subject IDs to their available modalities.
        w_counts: If True, include the count of available modalities for each subject.
        check: If True, train on random data
        """

        train_wide, feature_cols = build_q_matrix(train_df, availability_dict['train'], subject_col, q_col, label_col)
        val_wide, _= build_q_matrix(val_df, availability_dict['val'], subject_col, q_col, label_col)
            

        X_train, y_train = train_wide[feature_cols], train_wide["label"]
        X_val, y_val = val_wide[feature_cols], val_wide["label"]

        if check:
            rng = np.random.default_rng(random_state)

            X_train = pd.DataFrame(rng.integers(0, 2, size=X_train.shape),
                                index=X_train.index, columns=feature_cols)
            X_val   = pd.DataFrame(rng.integers(0, 2, size=X_val.shape),
                                index=X_val.index, columns=feature_cols)

        overlap = set(train_wide[subject_col]) & set(val_wide[subject_col])
        if overlap:
            print(f"Warning: {len(overlap)} subjects appear in both train and val (possible leakage).")

        if model == "logreg":
            clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        elif model == "rf":
            clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                        class_weight="balanced", random_state=random_state, n_jobs=-1)
        else:
            clf = model  # custom sklearn estimator

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)

        print(f"Train subjects: {len(train_wide)} | Val subjects: {len(val_wide)}")
        print(f"Val accuracy: {accuracy_score(y_val, y_pred):.3f}")
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X_val)
            try:
                if len(clf.classes_) == 2:
                    print(f"Val ROC AUC: {roc_auc_score(y_val, proba[:, 1]):.3f}")
                else:
                    print(f"Val ROC AUC (OvR macro): "
                        f"{roc_auc_score(y_val, proba, multi_class='ovr', labels=clf.classes_):.3f}")
            except ValueError as e:
                print(f"ROC AUC not computed: {e}")
        print(classification_report(y_val, y_pred, zero_division=0))
        print("Confusion matrix (rows = true, cols = predicted):")
        print(pd.DataFrame(confusion_matrix(y_val, y_pred, labels=clf.classes_),
                        index=clf.classes_, columns=clf.classes_))

        # Which q's matter most
        if hasattr(clf, "coef_") and clf.coef_.shape[0] == 1:
            imp = pd.Series(clf.coef_[0], index=feature_cols, name="logreg_coef")
        elif hasattr(clf, "feature_importances_"):
            imp = pd.Series(clf.feature_importances_, index=feature_cols, name="importance")
        else:
            imp = None
        if imp is not None:
            print("\nFeature effects:")
            print(imp.sort_values(key=np.abs, ascending=False).round(3).to_string())

        val_out = val_wide[[subject_col, "label"]].assign(pred=y_pred)
        return clf, train_wide, val_wide, val_out

    train_and_evaluate(pre_df_train, pre_df_val, availability_dict, model="rf")

def predict_from_sequence_patterns_train_epoch0(n_splits=5, random_state=42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                                 confusion_matrix, roc_auc_score)
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Load data
    parallel = 3
    version = "3"
    parallel_str = "" if parallel == 1 else f"_{parallel}"
    load_path = os.path.join(
        f"/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints{parallel_str}",
        f"v_{version}", "sequence_patterns_train_epoch0.csv")
    df = pd.read_csv(load_path)

    # Features, label, groups
    feature_cols = [f"q{q}" for q in range(1, 14)]  # q can be 1..13
    df["group"] = df["unique_id"].str.split("_").str[1]
    if df["group"].isna().any():
        raise ValueError(f"{df['group'].isna().sum()} rows have a unique_id with no group")
    X, y, groups = df[feature_cols], df["label"], df["group"]
    print(f"Rows: {len(df)} | Groups: {groups.nunique()} | "
          f"Max labels per group: {df.groupby('group')['label'].nunique().max()}")

    models = {
        "rf": RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                     random_state=random_state, n_jobs=-1),
        "logreg": make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=1000, class_weight="balanced")),
    }
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results = {}
    for name, clf in models.items():
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        fold_rows, fold_importances = [], []
        oof = df[["unique_id", "group", "label"]].assign(fold=-1, pred=-1, proba=np.nan)

        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups), start=1):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

            clf.fit(X_train, y_train)  # fit() retrains from scratch in each fold
            y_pred = clf.predict(X_val)
            proba = clf.predict_proba(X_val)[:, 1]

            fold_rows.append({
                "fold": fold,
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "roc_auc": roc_auc_score(y_val, proba),
                "balanced_acc": balanced_accuracy_score(y_val, y_pred),
                "accuracy": accuracy_score(y_val, y_pred),
                "majority_acc": (y_val == y_train.mode()[0]).mean(),  # always predict majority
            })

            # Drop in validation AUC when each feature is shuffled
            perm = permutation_importance(clf, X_val, y_val, scoring="roc_auc",
                                          n_repeats=5, random_state=random_state)
            fold_importances.append(perm.importances_mean)

            oof.loc[val_idx, "fold"] = fold
            oof.loc[val_idx, "pred"] = y_pred
            oof.loc[val_idx, "proba"] = proba

        # Summary
        fold_metrics = pd.DataFrame(fold_rows).set_index("fold")
        print("\nPer-fold metrics:")
        print(fold_metrics.round(3).to_string())
        print("\nMean ± std across folds:")
        for m in ["roc_auc", "balanced_acc", "accuracy", "majority_acc"]:
            print(f"  {m:<13} {fold_metrics[m].mean():.3f} ± {fold_metrics[m].std():.3f}")

        print("\nOut-of-fold classification report:")
        print(classification_report(y, oof["pred"], zero_division=0))
        print("Confusion matrix (rows = true, cols = predicted):")
        print(pd.DataFrame(confusion_matrix(y, oof["pred"], labels=[0, 1]), index=[0, 1], columns=[0, 1]))

        imp = pd.DataFrame(fold_importances, columns=feature_cols)
        importances = pd.DataFrame({"mean_auc_drop": imp.mean(), "std": imp.std()})
        importances = importances.sort_values("mean_auc_drop", ascending=False)
        print("\nPermutation importance (drop in validation AUC, ~0 = not useful):")
        print(importances.round(4).to_string())

        results[name] = {"fold_metrics": fold_metrics, "oof": oof, "importances": importances}

    return results

def compare_predictions_diff_sampling():
    source_path = "/home/a_morelli//models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_30/evaluation_on_val/X_window+digit_window+text_window"
    legacy_path = os.path.join(source_path, "per_step_predictions_legacy.csv")
    new_path = os.path.join(source_path, "per_step_predictions.csv")

    pred_column="predicted_label"
    true_label_column="true_label"

    legacy_df = pd.read_csv(legacy_path)
    new_df = pd.read_csv(new_path)

    #check correlation between length of sequence and the predicted probability of label 1
    def check_seq_len_correlation(legacy_df):
        #check if the prediction correlates with the sequence length (the number of rows for each unique_id)
        #sort the legacy_df by unique_id and slot
        legacy_df = legacy_df.sort_values(['unique_id', 'slot'])
        legacy_df['seq_len'] = legacy_df.groupby('unique_id').cumcount()
        from scipy.stats import spearmanr, pearsonr
        print(spearmanr(legacy_df['seq_len'], legacy_df['probability_1']))
        print(pearsonr(legacy_df['seq_len'], legacy_df['probability_1']))
        #non monotonic correlation
        legacy_df['len_bin'] = pd.qcut(legacy_df['seq_len'], q=10, duplicates='drop')
        summary = legacy_df.groupby('len_bin', observed=True)['probability_1'].agg(['mean', 'median', 'std', 'count'])
        print(summary)
        ax=summary['mean'].plot(marker='o', title='Mean probability_1 by sequence length decile')
        ax.set_xlabel('Sequence length decile')
        ax.set_ylabel('Mean probability_1')
        fig = ax.get_figure()
        fig.tight_layout()                      # keeps long bin labels from being cut off
        fig.savefig('prob_by_seq_len.png', dpi=150, bbox_inches='tight')
        plt.close(fig) 
        #compare ids at the same slot
        per_slot = (
            legacy_df.groupby('slot')
            .apply(lambda g: spearmanr(g['seq_len'], g['probability_1'])[0]
                    if g['seq_len'].nunique() > 1 else np.nan)
            .dropna()
        )
        print(per_slot.describe())   # consistently positive/negative → real length effect
    check_seq_len_correlation(legacy_df)

    #check duplicates
    print(f"Legacy duplicates: {legacy_df.duplicated(['unique_id', 'slot']).sum()}")
    print(f"New duplicates: {new_df.duplicated(['unique_id', 'slot']).sum()}")

    #get the set of unique_id in legacy_df and new_df
    legacy_ids = set(legacy_df['unique_id'])
    new_ids = set(new_df['unique_id'])

    #get the set of unique_id that are in legacy_df but not in new_df and vice versa
    legacy_only = legacy_ids - new_ids
    new_only = new_ids - legacy_ids
    print(f"Legacy only IDs: {len(legacy_only)}")
    print(f"New only IDs: {len(new_only)}")

    #get the unique unique_id, slot combinations and to the same as the unique_id check
    legacy_combos = set(zip(legacy_df['unique_id'], legacy_df['slot']))
    new_combos = set(zip(new_df['unique_id'], new_df['slot']))
    legacy_only_combos = legacy_combos - new_combos
    new_only_combos = new_combos - legacy_combos
    print(f"Legacy only unique_id, slot combinations: {len(legacy_only_combos)}")
    print(f"New only unique_id, slot combinations: {len(new_only_combos)}")

    #merge based on unique_id and slot and compare the predictions
    merged_df = pd.merge(legacy_df, new_df, on=['unique_id', 'slot'], suffixes=('_legacy', '_new'), how='outer', indicator=True)
    both = merged_df[merged_df['_merge'] == 'both']
    # real disagreements (treats NaN == NaN as equal)
    same = (both[f'{pred_column}_legacy'] == both[f'{pred_column}_new']) | \
        (both[f'{pred_column}_legacy'].isna() & both[f'{pred_column}_new'].isna())
    diff_df = both[~same]
    only_legacy = merged_df[merged_df['_merge'] == 'left_only']
    only_new    = merged_df[merged_df['_merge'] == 'right_only']
    print(f"Different predictions: {len(diff_df)}")
    #print(f"Only in legacy: {len(only_legacy)}, only in new: {len(only_new)}")
    #print(merged_df['_merge'].value_counts())
    #unique_ids in diff_df
    print(f"Unique IDs with different predictions: {diff_df['unique_id'].nunique()}")
    #ho many have true_label == 1 in diff_df
    print(f"Different predictions with true_label == 1: {len(diff_df[diff_df[true_label_column+'_new'] == 1])}")
    
#ROC and PR-auc curve
def plot_roc_pr_curves():
    from src.utils.evaluation.plotting_helpers import _load_roc_curve, _draw_roc_curves, _load_pr_curve, _draw_pr_curves
    dir_path = "/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_27"
    save_path = "/home/a_morelli/vscode_projects/model_training/src/tests/roc_pr_curves"
    os.makedirs(save_path, exist_ok=True)
    modalities = ['X_window','digit_window','text_window']
    #write all the combinations as modality[i] + modality[j] + modality[k] for i,j,k in combinations of 3 modalities
    from itertools import combinations
    modality_combinations = []
    for r in range(1, len(modalities) + 1):
        modality_combinations.extend(combinations(modalities, r))
    modality_names = ["+".join(combo) for combo in modality_combinations]
    print(f"Modality combinations: {modality_combinations}")
    print(f"Modality names: {modality_names}")
    prev_data_paths = []
    previous = []
    for combo in modality_names:
        prev_data_paths.append(os.path.join(dir_path, combo, "roc_curve_pre_diagnosis_validation.npz"))
        curve=_load_roc_curve(prev_data_paths[-1])
        curve['name'] = combo
        previous.append(curve)
    #order by the AUC value
    previous = sorted(previous, key=lambda x: x['auc'], reverse=True)
    _draw_roc_curves(previous, path=os.path.join(save_path, "roc_curves_comparison.png"),
                         title="ROC curves comparison", show_youden=True)
    prev_data_paths = []
    previous = []
    for combo in modality_names:
            prev_data_paths.append(os.path.join(dir_path, combo, "pr_curve_pre_diagnosis_validation.npz"))
            curve=_load_pr_curve(prev_data_paths[-1])
            curve['name'] = combo
            previous.append(curve)
    #order by the ap value
    previous = sorted(previous, key=lambda x: x['ap'], reverse=True)
    _draw_pr_curves(previous, path=os.path.join(save_path, "pr_curves_comparison.png"),
                            title="PR curves comparison", prevalence=previous[0]['prevalence'])

# Prepare datasets #
def prepare_handedness_datasets():
    source_folder = "/home/a_morelli/datasets/id_lists/"
    all_covariates_path=os.path.join(source_folder, "final_table_with_all_info_8_7_26.csv")
    all_df = pd.read_csv(all_covariates_path,encoding='cp1252')

    df_path = os.path.join(source_folder, "final_table_for_matching_splitted_13_7_26_pre_training.parquet")
    df = pd.read_parquet(df_path)

    save_path = os.path.join(source_folder, "handedness_training_set_2_10_26.parquet")

    id_col_source = 'ident_projet'
    id_col_target = 'unique_id' #is still in the form of ident_projet (non matched results ..)
    to_add=['lateralite']

    #check if the unique_id and lateralite column are in the dataframe
    if 'ident_projet' not in all_df.columns:
        print("ident_projet column not found in the dataframe")
    if 'lateralite' not in all_df.columns:
        print("lateralite column not found in the dataframe")
    
    #print the first value of unique_id in the df dataframe
    print(f"First value of unique_id in df: {df[id_col_target].iloc[0]}")

    #add the lateralite column from the all_df dataframe to the df dataframe by merging on the ident_projet column (all) and unique_id column (df)
    df = df.merge(all_df[[id_col_source]+to_add], left_on=id_col_target, right_on=id_col_source, how='left')

    #check the unique values and value counts of the lateralite column in the df dataframe
    print(f"Unique values of lateralite column in df: {df['lateralite'].unique()}")
    print(f"Value counts of lateralite column in df:\n{df['lateralite'].value_counts(dropna=False)}")
    #print the columns of the df dataframe
    print(f"Columns of df dataframe: {df.columns.tolist()}")

    #set split to 'impute' for rows where lateralite is NaN
    df.loc[df['lateralite'].isnull(), 'split'] = 'impute'
    #print the number of rows where split is 'impute'
    print(f"Number of rows where split is 'impute': {len(df[df['split'] == 'impute'])}")

    df_to_impute = df[df['split'] == 'impute']
    df_rest = df[df['split'] != 'impute']

    from sklearn.model_selection import train_test_split

    TRAIN, VAL, TEST = 0.70, 0.15, 0.15
    target = "lateralite"  # change to your class column name

    # Split off train, stratified on the target
    train_idx, temp_idx = train_test_split(
        df_rest.index, train_size=TRAIN, stratify=df_rest[target], random_state=42
    )

    # Split the rest into val and test, stratified again
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=TEST / (VAL + TEST),
        stratify=df_rest.loc[temp_idx, target], random_state=42
    )

    df_rest["split"] = "train"
    df_rest.loc[val_idx, "split"] = "val"
    df_rest.loc[test_idx, "split"] = "test"

    # Sanity check: sizes and class ratio per split
    print(df_rest["split"].value_counts())
    print(df_rest.groupby("split")[target].value_counts(normalize=True).unstack())

    #merge the df_rest and df_to_impute dataframes
    df = pd.concat([df_rest, df_to_impute], ignore_index=True)

    #impute NaN values with -1
    df['lateralite'] = df['lateralite'].fillna(-1)
    #convert the lateralite column to int
    df['lateralite'] = df['lateralite'].astype(int)

    #get the lateralite value counts for each split
    print("Lateralite value counts for each split:")
    for split in df['split'].unique():
        split_data = df[df['split'] == split]
        print(f"Split: {split}")
        print(split_data['lateralite'].value_counts(dropna=False))

    #save the dataframe to a parquet file
    df.to_parquet(save_path, index=False)
    print(f"Dataframe with lateralite column saved to {save_path}")

def prepare_case_dt_datasets():
    source_folder = "/home/a_morelli/datasets/id_lists/case_dt_df"
    path_training_set = os.path.join(source_folder, "PD_training_set_20_07_26.parquet")
    path_df_with_times = os.path.join(source_folder, "final_table_for_matching_splitted_13_7_26.csv")
    df_w_times = pd.read_csv(path_df_with_times)
    df = pd.read_parquet(path_training_set)
    '''columns = df_w_times.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(df_w_times.head())'''
    to_convert = [f'dateq{i}' for i in range(1, 14)]+['date_suivi_diag1_quest','birth_date']
    #convert the columns in to_convert to datetime format
    for col in to_convert:
        df_w_times[col] = pd.to_datetime(df_w_times[col], errors='coerce', format='%Y-%m-%d')
    #create a new column age_q{i} for i in 1..13 
    for i in range(1, 14):
        df_w_times[f'age_q{i}'] = (df_w_times[f'dateq{i}'] - df_w_times['birth_date']).dt.days / 365.25
    df_w_times['age_at_d'] = (df_w_times['date_suivi_diag1_quest'] - df_w_times['birth_date']).dt.days / 365.25
    df_w_times['age_at_date_suivi_diagnosis'] = (df_w_times['date_suivi_diag1_quest'] - df_w_times['birth_date']).dt.days / 365.25 
    

    #keep only these columns in df: unique_id,case_control
    df = df[['unique_id', 'case_control','diag_park_final1_quest']]
    #add the group column to df
    df['group'] = df['unique_id'].str.split('_').str[1]
    df['ident_projet'] = df['unique_id'].str.split('_').str[0]
    #sort the df dataframe by group and then by case_control (case_control==1 first)
    #df = df.sort_values(by=['group', 'case_control'], ascending=[True, False])
    #create a case_id column by associating all rows in the same group with the same ident_projet (that of the first row in the group with case_control==1)
    df['case_id'] = df.groupby('group')['ident_projet'].transform(lambda x: x.iloc[0] if (df.loc[x.index, 'case_control'] == 1).any() else x.iloc[0])
    #get the 'age_at_d' column value from df_w_times and add it to the corresponding rows in df based on the 'case_id' and 'ident_projet' columns
    df = df.merge(
        df_w_times[['ident_projet', 'age_at_d']].rename(columns={'ident_projet': 'case_id'}),
        on='case_id', how='left'
    )
    #add the columns case_dt_dateq{i} for i in 1..13 from df_w_times: case_dt_dateq{i}='age_at_d'-'age_q{i}' for the corresponding ident_projet
    for i in range(1, 14):
        df = df.merge(df_w_times[['ident_projet', f'age_q{i}']], 
                      on='ident_projet', how='left')
        df[f'case_dt_dateq{i}'] = df[f'age_q{i}'] - df['age_at_d'] 

    #now i have to fix the case_dt_dateq{i} columns for the rows where diag_park_final1_quest==1 (case_control==0) 
    #merge the age_at_date_suivi_diagnosis column from df_w_times to df based on the ident_projet column
    df = df.merge(df_w_times[['ident_projet', 'age_at_date_suivi_diagnosis']], on='ident_projet', how='left')
    mask = (df['diag_park_final1_quest'] == 1) & (df['case_control'] == 0)
    for i in range(1, 14):
        df.loc[mask, f'case_dt_dateq{i}'] = (
            df.loc[mask, f'age_q{i}'] - df.loc[mask, 'age_at_date_suivi_diagnosis']
        )
        #drop the age_q{i} column
        df = df.drop(columns=[f'age_q{i}'])
        

    
    columns = df.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(df.head(30))

    #save the df dataframe to a parquet file
    timestamp = pd.Timestamp.now().strftime("%d_%m_%y")
    save_path = os.path.join(source_folder, f"dt_{timestamp}.parquet")
    df.to_parquet(save_path, index=False)
    print(f"Dataframe with case_dt columns saved to {save_path}")
    return

def prepare_censoring_dt_datasets():
    '''
    like case_dt but uses the time of diagnosis of the case for computing the time for the controls questionnaires
    '''
    source_folder = "/home/a_morelli/datasets/id_lists"
    path_training_set = os.path.join(source_folder, "PD_training_set_20_07_26.parquet")
    path_df_with_times = os.path.join(source_folder, "final_table_for_matching_splitted_13_7_26.csv")
    save_folder = os.path.join(source_folder, "censoring_dt_df")
    os.makedirs(save_folder, exist_ok=True)

    df_w_times = pd.read_csv(path_df_with_times)
    df = pd.read_parquet(path_training_set)
    '''columns = df_w_times.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(df_w_times.head())'''
    to_convert = [f'dateq{i}' for i in range(1, 14)]+['date_suivi_diag1_quest','birth_date']
    #convert the columns in to_convert to datetime format
    for col in to_convert:
        df_w_times[col] = pd.to_datetime(df_w_times[col], errors='coerce', format='%Y-%m-%d')
    

    #keep only these columns in df: unique_id,case_control
    df = df[['unique_id', 'case_control','diag_park_final1_quest']]
    #add the group column to df
    df['group'] = df['unique_id'].str.split('_').str[1]
    df['ident_projet'] = df['unique_id'].str.split('_').str[0]
    #sort the df dataframe by group and then by case_control (case_control==1 first)
    #df = df.sort_values(by=['group', 'case_control'], ascending=[True, False])
    #create a case_id column by associating all rows in the same group with the same ident_projet (that of the first row in the group with case_control==1)
    df['case_id'] = df.groupby('group')['ident_projet'].transform(lambda x: x.iloc[0] if (df.loc[x.index, 'case_control'] == 1).any() else x.iloc[0])
    #get the date of diagnosis column value from df_w_times and add it to the corresponding rows in df based on the 'case_id' and 'ident_projet' columns
    df = df.merge(
        df_w_times[['ident_projet', 'date_suivi_diag1_quest']].rename(columns={'ident_projet': 'case_id'}),
        on='case_id', how='left'
    )
    #add the columns censoring_dt_dateq{i} for i in 1..13 from df_w_times: case_dt_dateq{i}='date_suivi_diag1_quest'-'dateq{i}' for the corresponding ident_projet
    for i in range(1, 14):
        df = df.merge(df_w_times[['ident_projet', f'dateq{i}']], 
                      on='ident_projet', how='left')
        df[f'censoring_dt_dateq{i}'] = (df[f'date_suivi_diag1_quest'] - df[f'dateq{i}']).dt.days / 365.25

    #for the cases selected as controls instead use their own date of diagnosis for computing the censoring_dt_dateq{i} values
    df = df.merge(
        df_w_times[['ident_projet', 'date_suivi_diag1_quest']],
        on='ident_projet', how='left', suffixes=('', '_case')
    )
    mask = (df['diag_park_final1_quest'] == 1) & (df['case_control'] == 0)
    for i in range(1, 14):
        df.loc[mask, f'censoring_dt_dateq{i}'] = (
            df.loc[mask, f'date_suivi_diag1_quest_case'] - df.loc[mask, f'dateq{i}']
        ).dt.days / 365.25
        #drop the dateq{i} column
        df = df.drop(columns=[f'dateq{i}'])
        

    
    columns = df.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(df.head(30))

    #save the df dataframe to a parquet file
    timestamp = pd.Timestamp.now().strftime("%d_%m_%y")
    save_path = os.path.join(save_folder, f"dt_{timestamp}.parquet")
    df.to_parquet(save_path, index=False)
    print(f"Dataframe with case_dt columns saved to {save_path}")
    return

def prepare_risk_dt_values():
    '''
    like case_dt but uses the time of diagnosis of the case for computing the time for the controls questionnaires
    '''
    source_folder = "/home/a_morelli/datasets/id_lists"
    path_training_set = os.path.join(source_folder, "PD_training_set_20_07_26.parquet")
    path_df_with_times = os.path.join(source_folder, "final_table_for_matching_splitted_13_7_26.csv")
    save_folder = os.path.join(source_folder, "risk_dt_df")
    os.makedirs(save_folder, exist_ok=True)

    df_w_times = pd.read_csv(path_df_with_times)
    df = pd.read_parquet(path_training_set)
    to_convert = [f'dateq{i}' for i in range(1, 14)]+['date_suivi_diag1_quest','birth_date']
    #convert the columns in to_convert to datetime format
    for col in to_convert:
        df_w_times[col] = pd.to_datetime(df_w_times[col], errors='coerce', format='%Y-%m-%d')
    

    #keep only these columns in df: unique_id,case_control
    df = df[['unique_id', 'case_control','diag_park_final1_quest']]
    #add the group column to df
    df['group'] = df['unique_id'].str.split('_').str[1]
    df['ident_projet'] = df['unique_id'].str.split('_').str[0]
    #merge the date_suivi_diag1_quest column from df_w_times to df 
    df = df.merge(
        df_w_times[['ident_projet', 'date_suivi_diag1_quest']],
        on='ident_projet', how='left'
    )
    #add the columns risk_dt_dateq{i} for i in 1..13 from df_w_times: case_dt_dateq{i}='date_suivi_diag1_quest'-'dateq{i}' for the corresponding ident_projet
    for i in range(1, 14):
        df = df.merge(df_w_times[['ident_projet', f'dateq{i}']], 
                        on='ident_projet', how='left')
        df[f'risk_dt_dateq{i}'] = (df[f'date_suivi_diag1_quest'] - df[f'dateq{i}']).dt.days / 365.25
        df = df.drop(columns=[f'dateq{i}'])
        

    
    columns = df.columns
    for col in columns:
        print(f"Column: {col}")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(df.head(30))

    #save the df dataframe to a parquet file
    timestamp = pd.Timestamp.now().strftime("%d_%m_%y")
    save_path = os.path.join(save_folder, f"dt_{timestamp}.parquet")
    df.to_parquet(save_path, index=False)
    print(f"Dataframe with case_dt columns saved to {save_path}")
    return

def prepare_age_datasets():
    source_folder = "/home/a_morelli/datasets/id_lists/"
    path_df_with_times = os.path.join(source_folder, "final_table_for_matching_splitted_13_7_26.csv")
    #all_df = pd.read_csv(os.path.join(source_folder, "final_table_with_all_info_8_7_26.csv"))
    df_w_times = pd.read_csv(path_df_with_times)

    #_show_columns(df_w_times)
    #return
    
    to_convert = [f'dateq{i}' for i in range(1, 14)]+['date_suivi_diag1_quest','birth_date']
    #convert the columns in to_convert to datetime format
    for col in to_convert:
        df_w_times[col] = pd.to_datetime(df_w_times[col], errors='coerce', format='%Y-%m-%d')
    #create a new column age_q{i} for i in 1..13 
    for i in range(1, 14):
        df_w_times[f'age_q{i}'] = (df_w_times[f'dateq{i}'] - df_w_times['birth_date']).dt.days / 365.25

    #compute followup_time as the time difference between date_suivi_diag1_quest and dateq1 in years, and add it as a new column to df_w_times
    df_w_times['follow_up_time'] = (df_w_times['date_suivi_diag1_quest'] - df_w_times['dateq1']).dt.days / 365.25 

    #drop all columns apart from ident_projet, age_q{i} and birth_date
    cols_to_keep = ['ident_projet', 'birth_date','follow_up_time'] + [f'age_q{i}' for i in range(1, 14)]
    df_w_times = df_w_times[cols_to_keep]

    #get the birth date of the oldest subject in the dataset and print it
    oldest_birth_date = df_w_times['birth_date'].min()
    #compute relative ages for each subject by subtracting the oldest birth date from the subject's birth date
    df_w_times['relative_age'] = ((df_w_times['birth_date'] - oldest_birth_date).dt.days / 365.25).round().astype(int)

    timestamp = pd.Timestamp.now().strftime("%d_%m_%y")
    save_path = os.path.join(source_folder, "age_df", f"age_df_{timestamp}.parquet")
    df_w_times.to_parquet(save_path, index=False)
    print(f"Age dataframe saved to {save_path}")

    return df_w_times


# MARK: test censoring_dt, case_dt
def test_censoring_case_dt():
    from src.utils.data_loading import return_dt_path, return_age_path, return_censoring_dt_path
    source_folder = "/home/a_morelli/datasets/id_lists/"
    path_training_set = os.path.join(source_folder, "PD_training_set_20_07_26.parquet")
    path_dt = return_dt_path(path_training_set)
    case_dt_df = pd.read_parquet(path_dt)
    path_censoring_dt = return_censoring_dt_path(path_training_set)
    censoring_dt_df = pd.read_parquet(path_censoring_dt)

    #_show_columns(case_dt_df)
    #_show_columns(censoring_dt_df)
    label_column = 'diag_park_final1_quest'
    case_control_column = 'case_control'

    #select the unique_ids where case_control==1 and diag_park_final1_quest==1in both dataframes, check they are the same and print the number of unique_ids
    case_dt_cases = case_dt_df[(case_dt_df[case_control_column] == 1) & (case_dt_df[label_column] == 1)]['unique_id'].unique()
    censoring_dt_cases = censoring_dt_df[(censoring_dt_df[case_control_column] == 1) & (censoring_dt_df[label_column] == 1)]['unique_id'].unique()
    assert set(case_dt_cases) == set(censoring_dt_cases), "Case unique_ids do not match between case_dt and censoring_dt dataframes"
    print(f"Number of unique_ids with case_control==1 and diag_park_final1_quest==1: {len(case_dt_cases)}") 
    PD_cases_ids  = set(case_dt_cases)

    #do the same for case_control==0 and diag_park_final1_quest==1
    case_dt_controls = case_dt_df[(case_dt_df[case_control_column] == 0) & (case_dt_df[label_column] == 1)]['unique_id'].unique()
    censoring_dt_controls = censoring_dt_df[(censoring_dt_df[case_control_column] == 0) & (censoring_dt_df[label_column] == 1)]['unique_id'].unique()
    assert set(case_dt_controls) == set(censoring_dt_controls), "Cases selected as control unique_ids do not match between case_dt and censoring_dt dataframes"
    print(f"Number of unique_ids with case_control==0 and diag_park_final1_quest==1: {len(case_dt_controls)}") 
    PD_cases_as_controls_ids  = set(case_dt_controls) 

    #repeat the same for case_control==0 and diag_park_final1_quest==0
    case_dt_negatives = case_dt_df[(case_dt_df[case_control_column] == 0) & (case_dt_df[label_column] == 0)]['unique_id'].unique()
    censoring_dt_negatives = censoring_dt_df[(censoring_dt_df[case_control_column] == 0) & (censoring_dt_df[label_column] == 0)]['unique_id'].unique()
    assert set(case_dt_negatives) == set(censoring_dt_negatives), "Negative unique_ids do not match between case_dt and censoring_dt dataframes"
    print(f"Number of unique_ids with case_control==0 and diag_park_final1_quest==0: {len(case_dt_negatives)}") 
    PD_negatives_ids  = set(case_dt_negatives) 

    case_dt_columns = [f'case_dt_dateq{i}' for i in range(1, 14)]
    censoring_dt_columns = [f'censoring_dt_dateq{i}' for i in range(1, 14)]

    def melt(df, case_dt_columns, prefix='case_dt_dateq'):

        long_df = df.melt(
            id_vars='unique_id',
            value_vars=case_dt_columns,
            var_name='q',
            value_name='time',
        )

        long_df['q'] = long_df['q'].str.removeprefix(prefix).astype(int)
        long_df = long_df.sort_values(['unique_id', 'q'], ignore_index=True)

        return long_df

    case_dt_melted= melt(case_dt_df, case_dt_columns, prefix='case_dt_dateq')
    censoring_dt_melted = melt(censoring_dt_df, censoring_dt_columns, prefix='censoring_dt_dateq')
    censoring_dt_melted['time'] = -censoring_dt_melted['time']

    #get the count of unique rows
    num_unique_case_dt = case_dt_melted.drop_duplicates(subset=['unique_id', 'q']).shape[0]
    num_unique_censoring_dt = censoring_dt_melted.drop_duplicates(subset=['unique_id', 'q']).shape[0]
    print(f"Number of unique rows in case_dt_melted: {num_unique_case_dt}")
    print(f"Number of unique rows in censoring_dt_melted: {num_unique_censoring_dt}")
    difference_dt = case_dt_melted.merge(censoring_dt_melted, on=['unique_id', 'q'], suffixes=('_case_dt', '_censoring_dt'))
    difference_dt['time_difference'] = difference_dt['time_case_dt'] - difference_dt['time_censoring_dt']
    #get number of unique rows after
    num_unique_difference_dt = difference_dt.drop_duplicates(subset=['unique_id', 'q']).shape[0]
    print(f"Number of unique rows in difference_dt: {num_unique_difference_dt}")


    def check_time_difference(difference_dt_source, case_dt_melted_source, censoring_dt_melted_source, unique_ids, q='5'):
        difference_dt = difference_dt_source[difference_dt_source['unique_id'].isin(unique_ids)]
        case_dt_melted = case_dt_melted_source[case_dt_melted_source['unique_id'].isin(unique_ids)]
        censoring_dt_melted = censoring_dt_melted_source[censoring_dt_melted_source['unique_id'].isin(unique_ids)]

        #describe the time_difference column
        print("Time difference statistics:")
        print(difference_dt['time_difference'].describe())

        print("Time_case_dt statistics at q={}:".format(q))
        print(case_dt_melted[case_dt_melted['q'] == int(q)]['time'].describe())
        print("Time_censoring_dt statistics at q={}:".format(q))
        print(censoring_dt_melted[censoring_dt_melted['q'] == int(q)]['time'].describe())
        print("Time_difference statistics at q={}:".format(q))
        #print(difference_dt[difference_dt['q'] == int(q)]['time difference'].describe())
        print("-"*100)

    print("checking time differences for PD cases:")
    check_time_difference(difference_dt, case_dt_melted, censoring_dt_melted, PD_cases_ids, q='5')

    print("checking time differences for PD cases as controls:")
    check_time_difference(difference_dt, case_dt_melted, censoring_dt_melted,PD_cases_as_controls_ids, q='5')

    print("checking time differences for PD negatives:")
    check_time_difference(difference_dt, case_dt_melted, censoring_dt_melted, PD_negatives_ids, q='5')

# MARK: estimate average number of frames per subject
def estimate_average_frames_per_subject(batch_size=32, num_batches=10):
    exp_params = {}
    exp_params['list_of_ids_paths'], exp_params['data_folder'], exp_params['grid_dict_path'] = return_file_paths('PD', False, False)
    pattern_sampler = build_pattern_sampler(exp_params) #pattern sampler is a tuple (sampler, chunk_lookup)

def expected_steps_per_subject(sampler, chunk_lookup, filter_modality=None, split="train",
                               uids=None, which="num_chunks", random_drop=None):
    """
    Expected number of steps (questionnaires in the sequence) per subject.

    A step at q counts if the pattern used for the subject has a 1 at q AND the subject
    itself has `which` > 0 at q for `filter_modality` (any modality if None).
    split="val":   own pattern -> exact count.
    split="train": mean over the subject's pool (uniform sampling) -> exact expectation.
    random_drop:   if set, train counts are scaled by (1 - random_drop).
    Returns a Series indexed by unique_id.
    """
    k = {"num_chunks": 0, "num_intersection": 1}[which]
    S, n_q = sampler.bank.shape

    # avail[s, q-1] = subject s has data at q for the filter modality
    avail = np.zeros((S, n_q), dtype=bool)
    for (u, q, m), vals in chunk_lookup.items():
        i = sampler.row.get(u)
        if i is None or (filter_modality is not None and m != filter_modality):
            continue
        if vals[k] > 0:
            avail[i, int(q) - 1] = True

    if split == "val":
        steps = (sampler.bank & avail).sum(axis=1).astype(float)
    else:
        sizes = np.diff(sampler.ptr)                          # pool size per subject (always >= 1)
        owner = np.repeat(np.arange(S), sizes)                # subject owning each pool entry
        per_entry = (sampler.bank[sampler.pool_idx] & avail[owner]).sum(axis=1)
        steps = np.add.reduceat(per_entry, sampler.ptr[:-1]) / sizes
        if random_drop:
            steps = steps * (1 - random_drop)

    s = pd.Series(steps, index=pd.Index(sampler.uids, name="unique_id"), name=f"expected_steps_{split}")
    return s if uids is None else s.loc[list(uids)]

# MARK: tests feature extraction
def check_extra_chunks_in_grids():
    c = pd.read_csv("/home/a_morelli/vscode_projects/model_training/results/tests/check_thresholds/X/cells.csv")
    n = c[c.ink >= 12].groupby("uid").size()
    num = c.groupby("uid").num.first().reindex(n.index)
    extra = n[n > num]
    print(len(extra)); print((n - num)[n > num].head(20))
    # if chunks fill the grid in row-major order, the unexpected cells are the ones at index >= num
    print(c[c.uid.isin(extra.index) & (c.ink > 0) & (c.cell >= c.num)][["uid", "cell", "ink", "n_comp"]].head(20))

    ids = ["A5J0X2H8_0375", "B0H3C1R2_0781", "D0F2V9L8_0598"]
    print(c[c.uid.isin(ids)].groupby(["uid", "q"]).agg(num=("num", "first"), cells=("cell", "nunique")))

# MARK: Debug matching
def check_relative_ages(age_df=None):
    from src.utils.data_loading import return_age_path,return_dt_path, return_pattern_df_path
    source_folder = "/home/a_morelli/datasets/id_lists/"
    train_df_path = os.path.join(source_folder, "PD_training_set_20_07_26.parquet")
    age_path = return_age_path(train_df_path)

    print(f"Loading train_df from {train_df_path}", flush=True)
    train_df = pd.read_parquet(train_df_path)
    print(f"Loading age_df from {age_path}", flush=True)
    if age_df is None:
        age_df = pd.read_parquet(age_path)

    #check if relative_age column exists in both dataframes
    if 'relative_age' not in train_df.columns:
        print("Error: 'relative_age' column not found in train_df")
        return
    if 'relative_age' not in age_df.columns:
        print("Error: 'relative_age' column not found in age_df")
        return

    #get the statistics for the 'relative_age' column in both dataframes
    print("Statistics for 'relative_age' in train_df:")
    print(train_df['relative_age'].describe())
    print("Statistics for 'relative_age' in age_df:")
    print(age_df['relative_age'].describe())

    train_df['ident_projet'] = train_df['unique_id'].str.split('_').str[0]
    #match by ident_projet and describe the difference in relative_age between the two dataframes
    merged_df = train_df.merge(age_df[['ident_projet', 'relative_age']], on='ident_projet', suffixes=('_train', '_age'))
    merged_df['relative_age_diff'] = merged_df['relative_age_train'] - merged_df['relative_age_age']
    print("Statistics for 'relative_age_diff' between train_df and age_df:")
    print(merged_df['relative_age_diff'].describe())

    #get the ident_projet of the value with relative_age==0 in both dataframes
    train_zero_age = train_df[train_df['relative_age'] == 0]['ident_projet'].unique()
    age_zero_age = age_df[age_df['relative_age'] == 0]['ident_projet'].unique()
    print(f"Ident_projet with relative_age==0 in train_df: {train_zero_age}")
    print(f"Ident_projet with relative_age==0 in age_df: {age_zero_age}")

    return


# MARK: risk model
def check_case_quantiles():
    df = pd.read_csv("/home/a_morelli/models/model_training_logs/PD/convnext_tiny_model_results/checkpoints/v_27/all/per_step_predictions.csv")
    #ignore case_dt>=0 (i.e. questionnaires after diagnosis) for the quantiles
    df = df[df["case_dt"] < 0]
    t = -df.loc[df["true_label"] == 1, "case_dt"]          # years before diagnosis, case images
    print(t.describe())
    print(t.quantile([.2, .4, .6, .8]).round(1))           # equal-count boundaries as a starting point
    print((t < 0).sum(), "case images after diagnosis")    # these would need excluding

# MARK: model comparison
def reset_progress():
    import shutil
    comparison_dir="/home/a_morelli/models/model_training_logs/PD/comparisons_DL/24_12_26"
    p = os.path.join(comparison_dir, "progress.json")
    shutil.copy(p, p + ".bak")
    d = json.load(open(p))
    for uid in [u for u, e in d.items() if e.get("config") == "convnext_tiny/cross_sectional.yaml"]:
        print("reset", uid, d.pop(uid).get("run_dir"))
    json.dump(d, open(p, "w"), indent=2, sort_keys=True)
def check_comparison_status():
    comparison_dir="/home/a_morelli/models/model_training_logs/PD/comparisons_DL/24_12_26"
    configs_folder = "/home/a_morelli/vscode_projects/model_training/configs/comparison_DL"
    #r = get_run("942ad2009e7a", comparison_dir, configs_folder=configs_folder, verbose=False)   # one row per run
    #r2 = get_run("48332aa7b690", comparison_dir, configs_folder=configs_folder, verbose=False)   # one row per run
    df = list_runs(comparison_dir, configs_folder)   # one row per ID
    #print(r)
    #print(r2)

    #filter only the runs with status!=finished
    df = df[df["status"] != "finished"]

    #filter only the runs that have bests as a substring in the config column
    #df = df[df["config"].str.contains("bests")]
    
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(df)


# MARK: val_at:
def test_val_at():
    import torch
    from src.utils.training_utils.pd_training.metrics.at_horizon import last_step_before
    d = "cuda" if torch.cuda.is_available() else "cpu"
    bad = 0
    for _ in range(200):
        seq = torch.arange(16).repeat_interleave(8)
        t = (torch.rand(16, 8) * 25 - 20).sort(1).values.flatten()
        bad += (last_step_before(t, seq, 16, -1.) != last_step_before(t.to(d), seq.to(d), 16, -1.).cpu()).sum().item()
    print(d, "wrong steps:", bad, "of", 200 * 16)

# MARK: others
import torch
def debug_print_batch_meta_this(batch, subject_ids=None, slot_to_q=None, max_subjects=None):
    """
    Print all non-image elements of a batch from collate_variable_sequences.

    batch : (frames, seq_ids, slot_ids, lengths, labels, resizing_factors, subjects)
        frames is skipped; everything else is printed.
    subject_ids : optional list[str] (used if batch doesn't already carry it)
    slot_to_q   : optional dict/callable slot->label (else "q{slot+1}")
    """
    # unpack, tolerating the 5- or 6-element variant
    frames, seq_ids, slot_ids, lengths, labels, resizing_factors,subject_ids, modalities, *_ = batch
    global_properties = getattr(batch, "global_properties", None)   # None instead of an error
    local_properties  = getattr(batch, "local_properties", None)    # None instead of an error
    mask_properties   = getattr(batch, "view_mask", None)     # None instead of an error

 
    seq_ids  = seq_ids.cpu()
    slot_ids = slot_ids.cpu()
    lengths  = lengths.cpu()
    B = lengths.size(0)
    N = seq_ids.size(0)

    if slot_to_q is None:
        slot_name = lambda s: f"q{s + 1}"
    elif callable(slot_to_q):
        slot_name = slot_to_q
    else:
        slot_name = lambda s: slot_to_q.get(s, f"q{s + 1}")

    print("=" * 60)
    print(f"BATCH META   B={B} subjects   N={N} frames   "
          f"frames.shape={tuple(frames.shape)}")
    print("-" * 60)

    # raw collated arrays (everything that isn't the image tensor)
    print(f"lengths   ({tuple(lengths.shape)}): {lengths.tolist()}")
    print(f"labels    ({tuple(labels.shape)}): "
          f"{labels.tolist() if torch.is_tensor(labels) else labels}")
    print(f"seq_ids   ({tuple(seq_ids.shape)}): {seq_ids.tolist()}")
    print(f"slot_ids  ({tuple(slot_ids.shape)}): {slot_ids.tolist()}")
    print(f"resizing_factors ({len(resizing_factors)}): {resizing_factors}")
    print(f"subject_ids ({len(subject_ids)}): {list(subject_ids)}")
    print(f"modalities ({len(modalities)}): {modalities}")
    if global_properties is not None:
        print(f"global_properties ({global_properties.shape}): {global_properties}")
    if local_properties is not None:
        print(f"local_properties ({local_properties.shape}): {local_properties}")
    if mask_properties is not None:
        #print(f"view_mask ({mask_properties.shape}): {mask_properties[:2]} ...")
        print(f"view_mask ({mask_properties.shape}): ...")
        for i, mask in  enumerate(mask_properties):
            print(i, "-> ", mask)
    else:
        print("view_mask: None")

    # consistency check: lengths must match the frame counts implied by seq_ids
    counts = torch.bincount(seq_ids, minlength=B)
    mismatch = (counts != lengths).nonzero(as_tuple=True)[0].tolist()
    print("-" * 60)
    print(f"frames per subject (from seq_ids): {counts.tolist()}")
    if mismatch:
        print(f"  ** WARNING: lengths != seq_id counts at subjects {mismatch} **")
    else:
        print("  lengths consistent with seq_ids ✓")

    # per-subject breakdown
    print("-" * 60)
    n_show = B if max_subjects is None else min(B, max_subjects)
    for b in range(n_show):
        sel = (seq_ids == b).nonzero(as_tuple=True)[0]
        sel = sel[torch.argsort(slot_ids[sel])]            # slot order
        slots = slot_ids[sel].tolist()
        qs    = [slot_name(s) for s in slots]

        sid = subject_ids[b] if subject_ids is not None else f"subject_{b}"
        lab = labels[b].item() if torch.is_tensor(labels) else labels[b]

        dup = len(slots) != len(set(slots))
        print(f"[{b}] {sid}  label={lab}  T={len(slots)}  "
              f"slots={slots}  questionnaires={qs}"
              + ("   ** DUPLICATE SLOT **" if dup else ""))
    print("=" * 60)

def check_label_match(df1,df2):
    df1 = df1.rename(columns={'unique_id': 'subject_id'})
    import pandas as pd

    key = 'subject_id'

    # one value per subject on each side (and catch subjects with conflicting values)
    def per_subject(df, col):
        n = df.groupby(key)[col].nunique(dropna=True)
        if (n > 1).any():
            print(f'{col}: {int((n > 1).sum())} subjects with >1 distinct value:',
                n[n > 1].index.tolist()[:10])
        return df.groupby(key)[col].first()

    a = per_subject(df1, 'diag_park_final1_quest')
    b = per_subject(df2, 'label')

    # make the keys the same type (e.g. 12 vs '12')
    a.index = a.index.astype(str)
    b.index = b.index.astype(str)

    m = pd.concat([a, b], axis=1, join='outer')
    m.columns = ['diag', 'label']

    both = m.dropna()
    same = both['diag'].astype(int) == both['label'].astype(int)  # drop astype(int) if not numeric

    print(f'subjects only in df1: {m["label"].isna().sum()}, only in df2: {m["diag"].isna().sum()}')
    print(f'compared: {len(both)}, matching: {same.sum()}, mismatching: {(~same).sum()}')
    print('identical:', bool(same.all()) and len(both) == len(m))

    mismatches = both[~same]
    print(mismatches.head(20))
    print(pd.crosstab(both['diag'], both['label']))   # shows how values map onto each other

if __name__ == "__main__":
    #predict_from_sequence_patterns_train_epoch0()
    #inspect_risk_dt_df()
    #test_val_at()
    #reset_progress()
    #check_comparison_status()
    #open_exp_parameters()
    #test_censoring_case_dt()
    prepare_censoring_dt_datasets()