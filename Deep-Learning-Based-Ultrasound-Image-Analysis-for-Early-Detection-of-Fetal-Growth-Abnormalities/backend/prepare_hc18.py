import os
import shutil
import pandas as pd
from pathlib import Path

def prepare_hc18():
    csv_path = Path('backend/datasetdeep/training_set_pixel_size_and_HC.csv')
    source_dir = Path('backend/datasetdeep/training_set/training_set')
    target_dir = Path('backend/prepared_data')

    if not csv_path.exists():
        print(f"CSV not found: {csv_path}")
        return
    if not source_dir.exists():
        print(f"Source dir not found: {source_dir}")
        return

    print("Loading CSV...")
    df = pd.read_csv(csv_path)

    # Calculate percentiles
    hc_col = 'head circumference (mm)'
    p20 = df[hc_col].quantile(0.20)
    p80 = df[hc_col].quantile(0.80)
    print(f"HC Percentiles -> 20th: {p20:.2f}, 80th: {p80:.2f}")

    classes = ['normal', 'fgr', 'abnormal']
    for c in classes:
        (target_dir / 'images' / 'train' / c).mkdir(parents=True, exist_ok=True)
        (target_dir / 'masks' / 'train' / c).mkdir(parents=True, exist_ok=True)

    def get_class(hc):
        if hc <= p20:
            return 'fgr'
        elif hc >= p80:
            return 'abnormal'
        else:
            return 'normal'

    count = 0
    missing = 0

    print("Copying files into sorted directories...")
    for _, row in df.iterrows():
        img_name = row['filename']
        hc_val = row[hc_col]
        img_path = source_dir / img_name
        
        # In HC18, masks are named _Annotation.png
        mask_name = img_name.replace('.png', '_Annotation.png')
        if '_HC.png' in img_name:
            mask_name = img_name.replace('_HC.png', '_HC_Annotation.png')
            
        mask_path = source_dir / mask_name

        if img_path.exists() and mask_path.exists():
            cls = get_class(hc_val)
            
            shutil.copy(img_path, target_dir / 'images' / 'train' / cls / img_name)
            shutil.copy(mask_path, target_dir / 'masks' / 'train' / cls / mask_name)
            count += 1
            if count % 100 == 0:
                print(f"Processed {count} images...")
        else:
            missing += 1

    print(f"Done! Copied {count} pairs. Missing pairs: {missing}.")

if __name__ == '__main__':
    prepare_hc18()
