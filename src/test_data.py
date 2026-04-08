from pathlib import Path
import glob

DATA_DIR = Path("data/kaggle_3m")
mask_files = glob.glob(str(DATA_DIR / "**" / "*_mask.tif"), recursive=True)

print("Found mask files:", len(mask_files))
if mask_files:
    print("Example:", mask_files[0])
else:
    print("No masks found. Check folder path.")
