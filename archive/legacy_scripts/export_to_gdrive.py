# ==============================================================================
# GOOGLE DRIVE AUTOMATED EXPORTER
# ------------------------------------------------------------------------------
# Zips generated simulation datasets (Phase 1 & Phase 2) and exports them directly
# to Google Drive via mounted Drive folder, PyDrive2 API, or Rclone.
# ==============================================================================

import os
import sys
import shutil
import argparse
from pathlib import Path

def create_dataset_zips(sim_dir: Path, ml_dir: Path, output_zip_dir: Path):
    """Zips dataset folders for fast transfer."""
    output_zip_dir.mkdir(parents=True, exist_ok=True)
    
    sim_zip = output_zip_dir / "PipeTwin_Dataset_Physics"
    ml_zip = output_zip_dir / "PipeTwin_Dataset_ML_Ready"
    
    print(f"📦 Compressing Physics Dataset ({sim_dir}) -> {sim_zip}.zip...")
    if sim_dir.exists():
        shutil.make_archive(str(sim_zip), "zip", sim_dir)
        print(f"✅ Created {sim_zip}.zip ({os.path.getsize(str(sim_zip) + '.zip') / 1e6:.1f} MB)")
    else:
        print(f"⚠️ Warning: Simulation directory {sim_dir} does not exist.")

    print(f"📦 Compressing ML Ready Dataset ({ml_dir}) -> {ml_zip}.zip...")
    if ml_dir.exists():
        shutil.make_archive(str(ml_zip), "zip", ml_dir)
        print(f"✅ Created {ml_zip}.zip ({os.path.getsize(str(ml_zip) + '.zip') / 1e6:.1f} MB)")
    else:
        print(f"⚠️ Warning: ML directory {ml_dir} does not exist.")

def export_to_google_drive(gdrive_target_folder: str, zip_dir: Path):
    """Copies zipped datasets to Google Drive destination."""
    target_path = Path(gdrive_target_folder)
    
    if target_path.exists():
        print(f"🚀 Exporting zipped datasets directly to mounted Google Drive: {target_path}...")
        target_path.mkdir(parents=True, exist_ok=True)
        for zip_file in zip_dir.glob("*.zip"):
            dest_file = target_path / zip_file.name
            print(f"🚚 Copying {zip_file.name} -> {dest_file}...")
            shutil.copy2(zip_file, dest_file)
            print(f"✅ Transferred {zip_file.name} successfully!")
        print("🎉 All datasets exported to Google Drive!")
        return

    # Attempt PyDrive2 / Rclone if mounted folder is not present
    print("Checking for PyDrive2 or Rclone Google Drive integrations...")
    try:
        from pydrive2.auth import GoogleAuth
        from pydrive2.drive import GoogleDrive

        print("Authenticating with PyDrive2 Google Drive API...")
        gauth = GoogleAuth()
        gauth.CommandLineAuth()
        drive = GoogleDrive(gauth)

        for zip_file in zip_dir.glob("*.zip"):
            print(f"Uploading {zip_file.name} to Google Drive root...")
            gfile = drive.CreateFile({"title": zip_file.name})
            gfile.SetContentFile(str(zip_file))
            gfile.Upload()
            print(f"✅ Uploaded {zip_file.name} to Google Drive!")
        return
    except Exception as e:
        print(f"Note: PyDrive2 export unavailable: {e}")

    # Fallback Rclone check
    rclone_exit = os.system(f"rclone copy {zip_dir} gdrive:PipeTwin_Outputs/")
    if rclone_exit == 0:
        print("✅ Exported via Rclone to gdrive:PipeTwin_Outputs/")
    else:
        print(f"\n💡 Manual Step: Local zip files are ready in '{zip_dir}'.")
        print(f"You can download them or move them to Google Drive.")

def main():
    parser = argparse.ArgumentParser(description="Export PipeTwin-450 Datasets to Google Drive")
    parser.add_argument("--sim-dir", type=str, default="dataset_output", help="Physics dataset directory")
    parser.add_argument("--ml-dir", type=str, default="dataset_output_ml", help="ML dataset directory")
    parser.add_argument("--zip-dir", type=str, default="kaggle_zips", help="Directory to store zip archives")
    parser.add_argument("--gdrive-folder", type=str, default="/content/drive/MyDrive/PipeTwin_Outputs", help="Mounted Google Drive path")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    sim_dir = project_root / args.sim_dir
    ml_dir = project_root / args.ml_dir
    zip_dir = project_root / args.zip_dir

    create_dataset_zips(sim_dir, ml_dir, zip_dir)
    export_to_google_drive(args.gdrive_folder, zip_dir)

if __name__ == "__main__":
    main()
