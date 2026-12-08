"""
scripts/download_fastmri_knee.py - FastMRI Knee Auto-Downloader and Selective Extractor.

Features:
1. Stream Extraction (Default): Streams directly over HTTP from fastMRI S3 URL into tarfile,
   extracting only the first N volumes (e.g. 5 files) on the fly, then immediately terminates curl!
   This downloads ~1 GB in ~3 minutes instead of downloading all 92 GB in 6.5 hours!
2. Partial Archive Extraction: If an archive was already partially downloaded, extracts files
   directly from the existing downloaded bytes without redownloading.
3. Resumable Full Download (--full-download): Option to download the complete 92GB archive if desired.
4. Preserves security: reads presigned URLs from local uncommitted file or CLI.
"""

import os
import sys
import time
import tarfile
import argparse
import subprocess
import shutil


TRANSIENT_CURL_EXIT_CODES = {6, 7, 18, 28, 35, 52, 55, 56, 92}


def download_with_curl(url, output_path, max_attempts=200):
    """Downloads archive using curl with resume support (-C -) and Python-managed retries.

    Note: We intentionally omit curl's --retry flag because curl's internal retry
    rewinds to the original -C offset and discards bytes downloaded during that run.
    Letting curl exit and re-invoking `curl -C -` preserves every downloaded byte.
    """
    complete_marker = output_path + ".complete"
    if os.path.exists(complete_marker) and os.path.exists(output_path):
        print(f"Archive already completely downloaded: {output_path} ({os.path.getsize(output_path) / (1024**3):.2f} GB)")
        return

    print(f"Downloading full archive to: {output_path}")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cmd = [
        "curl",
        "-C", "-",
        "--fail",
        "-L",
        "--connect-timeout", "30",
        "--speed-limit", "10240",
        "--speed-time", "45",
        "-o", output_path,
        url,
    ]
    print(f"Running: {' '.join(cmd[:5])} ... [URL hidden] -o {output_path}")

    for attempt in range(1, max_attempts + 1):
        prev_bytes = os.path.getsize(output_path) if os.path.exists(output_path) else 0
        result = subprocess.run(cmd)
        if result.returncode == 0:
            with open(complete_marker, "w") as f:
                f.write("complete\n")
            print(f"Download complete: {output_path} ({os.path.getsize(output_path) / (1024**3):.2f} GB)")
            return

        curr_bytes = os.path.getsize(output_path) if os.path.exists(output_path) else 0
        if result.returncode not in TRANSIENT_CURL_EXIT_CODES or attempt == max_attempts:
            raise RuntimeError(f"Download failed with exit code {result.returncode} after {attempt} attempt(s)")

        wait_sec = 5 if curr_bytes > prev_bytes else min(60, 5 * attempt)
        print(
            f"\n[WARN] curl exited with transient code {result.returncode} at {curr_bytes / (1024**3):.2f} GB "
            f"(attempt {attempt}/{max_attempts}). Resuming in {wait_sec}s..."
        )
        time.sleep(wait_sec)


def _strip_knee_prefix(name):
    return name[len("knee_"):] if name.startswith("knee_") else name


def _extract_member_atomic(tar, member, dest):
    """Extracts a tar member via a temporary file so interrupted runs leave no corrupt .h5 files."""
    if member.size > 0 and os.path.exists(dest) and os.path.getsize(dest) == member.size:
        return False

    f_in = tar.extractfile(member)
    if not f_in:
        return False

    tmp_dest = dest + ".tmp"
    try:
        with open(tmp_dest, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.replace(tmp_dest, dest)
    except Exception:
        if os.path.exists(tmp_dest):
            os.remove(tmp_dest)
        raise
    return True


def extract_volumes(archive_path, extract_dir, max_volumes=5):
    """
    Extracts up to max_volumes .h5 files from the tar.xz archive (<= 0 extracts all).
    Uses sequential streaming mode ('r|*') which works on partial/in-progress archives.
    Returns (volume_count, completed_cleanly).
    """
    extract_all = max_volumes is None or max_volumes <= 0
    print(f"\nOpening archive: {archive_path}")
    os.makedirs(extract_dir, exist_ok=True)

    extracted_count = 0
    completed_cleanly = False
    try:
        with tarfile.open(archive_path, "r|*") as tar:
            for member in tar:
                if member.name.endswith(".h5"):
                    fname = os.path.basename(member.name)
                    dest = os.path.join(extract_dir, fname)
                    target_label = "All" if extract_all else str(max_volumes)
                    wrote = _extract_member_atomic(tar, member, dest)
                    extracted_count += 1
                    status = "Extracting" if wrote else "Already exists"
                    print(f"  {status} [{extracted_count}/{target_label}]: {fname} ({member.size / (1024**2):.1f} MB)...")

                    if not extract_all and extracted_count >= max_volumes:
                        print(f"Reached target volume count ({max_volumes}). Stopping extraction.")
                        completed_cleanly = True
                        break
            else:
                completed_cleanly = True
    except Exception as e:
        print(f"Note: archive stream reached end or cutoff: {e}")

    print(f"Extraction finished! Processed {extracted_count} .h5 volumes in: {extract_dir}")
    return extracted_count, completed_cleanly


def stream_download_and_extract(url, extract_dir, max_volumes=5):
    """
    Direct HTTP streaming: pipes curl stdout directly into tarfile without saving the archive to disk.
    Terminates curl immediately once max_volumes .h5 files are extracted (<= 0 extracts all).
    """
    extract_all = max_volumes is None or max_volumes <= 0
    target_label = "All" if extract_all else str(max_volumes)
    print(f"\n[STREAM MODE] Streaming directly from fastMRI S3 URL...")
    print(f"Target: Extract {target_label} volumes directly to: {extract_dir}")
    os.makedirs(extract_dir, exist_ok=True)

    cmd = [
        "curl",
        "-sS",
        "--fail",
        "-L",
        "--retry", "5",
        "--retry-delay", "3",
        url
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    extracted_count = 0
    stopped_early = False
    stream_error = None
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|*") as tar:
            for member in tar:
                if member.name.endswith(".h5"):
                    fname = os.path.basename(member.name)
                    dest = os.path.join(extract_dir, fname)
                    wrote = _extract_member_atomic(tar, member, dest)
                    extracted_count += 1
                    status = "Streaming & extracting" if wrote else "Already exists"
                    print(f"  {status} [{extracted_count}/{target_label}]: {fname} ({member.size / (1024**2):.1f} MB)...")
                    if not extract_all and extracted_count >= max_volumes:
                        print(f"Target count of {max_volumes} reached! Stopping download stream.")
                        stopped_early = True
                        break
    except Exception as e:
        stream_error = e
        print(f"Notice: stream completed or closed ({e})")
    finally:
        if proc.stdout:
            proc.stdout.close()
        if stopped_early and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        else:
            proc.wait()

    if not stopped_early and proc.returncode not in (0, None):
        raise RuntimeError(f"Streaming download failed (curl exit code {proc.returncode}): {stream_error or 'unknown error'}")

    print(f"Stream extraction complete! Processed {extracted_count} volumes in {extract_dir}")
    return extracted_count


def resolve_target_url(target, url_file):
    """Resolves a presigned URL from url_file using exact key matching first, then substring fallback."""
    if not url_file or not os.path.exists(url_file):
        return None

    target_clean = _strip_knee_prefix(target)
    fallback_url = None
    with open(url_file, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if key == target or _strip_knee_prefix(key) == target_clean:
                    return val
            elif target in line or target_clean in line:
                if "(" in line and ")" in line:
                    fallback_url = fallback_url or line.split("(")[1].split(")")[0].strip()
                else:
                    fallback_url = fallback_url or line
    return fallback_url


def main():
    parser = argparse.ArgumentParser(description="Download and extract FastMRI Knee dataset")
    parser.add_argument("--url", type=str, default=None, help="Presigned download URL from fastMRI email")
    parser.add_argument("--url-file", type=str, default="data/fastmri_urls.txt", help="Path to text file containing URLs")
    parser.add_argument("--target", type=str, default="multicoil_train_batch_0",
                        help="Target dataset split to download")
    parser.add_argument("--dest-dir", type=str, default=None, help="Directory to store extracted .h5 files")
    parser.add_argument("--archive-dir", type=str, default=None, help="Archive directory for downloaded .tar.xz archive")
    parser.add_argument("--max-extract", type=int, default=5,
                        help="Max volumes to extract (default: 5, perfect for first run; set to 0 for all)")
    parser.add_argument("--full-download", action="store_true", help="Download the full archive file before extracting (resumable)")
    parser.add_argument("--skip-download", action="store_true", help="Skip download, extract from existing archive only")
    parser.add_argument("--cleanup-archive", action="store_true", help="Remove downloaded .tar.xz archive after successful full extraction")
    parser.add_argument("--dry-run", action="store_true", help="Validate URL and print planned paths without downloading")

    args = parser.parse_args()
    extract_all = args.max_extract is None or args.max_extract <= 0

    # Determine paths
    user = os.environ.get("USER", "user")
    scratch_base = f"/scratch/{user}/fastmri_knee" if os.path.exists(f"/scratch/{user}") else "./data/fastmri_knee"
    archive_dir = args.archive_dir or os.path.join(scratch_base, "archives")
    if args.dest_dir:
        dest_dir = args.dest_dir
    elif "train" in args.target:
        dest_dir = os.path.join(scratch_base, "multicoil_train" if "multicoil" in args.target else "singlecoil_train")
    elif "test" in args.target:
        dest_dir = os.path.join(scratch_base, "multicoil_test" if "multicoil" in args.target else "singlecoil_test")
    else:
        dest_dir = os.path.join(scratch_base, "multicoil_val" if "multicoil" in args.target else "singlecoil_val")

    # Resolve URL
    url = args.url or resolve_target_url(args.target, args.url_file)

    if not url and not args.skip_download:
        if sys.stdin.isatty():
            print("\n" + "=" * 65)
            print(f" Presigned URL Required for Target: {args.target}")
            print("=" * 65)
            print("Please paste the presigned S3 download link from your fastMRI email:")
            user_input = input("URL: ").strip()
            if user_input:
                url = user_input
                os.makedirs(os.path.dirname(os.path.abspath(args.url_file)), exist_ok=True)
                with open(args.url_file, "a") as f:
                    f.write(f"\n{args.target}={url}\n")
                print(f"[OK] Saved URL to '{args.url_file}' for future runs.")

    if not url and not args.skip_download:
        raise ValueError(
            f"No URL found for target '{args.target}'. "
            f"Please supply --url '<URL>' or populate '{args.url_file}'."
        )

    if args.url and not os.path.exists(args.url_file):
        os.makedirs(os.path.dirname(os.path.abspath(args.url_file)), exist_ok=True)
        with open(args.url_file, "a") as f:
            f.write(f"\n{args.target}={url}\n")

    archive_filename = f"{args.target if args.target.startswith('knee_') else 'knee_' + args.target}.tar.xz"
    archive_path = os.path.join(archive_dir, archive_filename)
    target_done_marker = os.path.join(dest_dir, f".{args.target}.done")

    if args.dry_run:
        print("[DRY RUN] Configuration validated successfully:")
        print(f"  Target: {args.target}")
        print(f"  URL resolved: {(url[:60] + '...[TRUNCATED]') if url else 'N/A (--skip-download)'}")
        print(f"  Archive path: {archive_path}")
        print(f"  Extract destination: {dest_dir}")
        print(f"  Max volumes to extract: {'All' if extract_all else args.max_extract}")
        print(f"  Full resumable download: {args.full_download}")
        return

    # Check 0: Did we already completely extract this exact target split?
    existing_h5 = [f for f in os.listdir(dest_dir) if f.endswith(".h5")] if os.path.exists(dest_dir) else []
    if extract_all and os.path.exists(target_done_marker) and len(existing_h5) > 0:
        print(f"\n[OK] Target '{args.target}' already completely extracted ({len(existing_h5)} .h5 files in {dest_dir}). Skipping.")
    # Check 1: Do we already have enough .h5 files in destination directory (only applies when max_extract > 0)?
    elif not extract_all and len(existing_h5) >= args.max_extract:
        print(f"\n[OK] Found {len(existing_h5)} .h5 volumes already in {dest_dir}. Skipping download/extraction.")
    # Check 2: Full resumable download requested (or --skip-download from existing archive)
    elif args.full_download or args.skip_download:
        if not args.skip_download:
            download_with_curl(url, archive_path)
        elif not os.path.exists(archive_path):
            raise FileNotFoundError(f"Archive not found for --skip-download: {archive_path}")
        extracted, completed_cleanly = extract_volumes(archive_path, dest_dir, max_volumes=args.max_extract)
        if not completed_cleanly:
            raise RuntimeError(f"Archive extraction did not complete cleanly for {archive_path}")
        if extract_all:
            with open(target_done_marker, "w") as f:
                f.write(f"extracted={extracted}\n")
        if args.cleanup_archive and os.path.exists(archive_path):
            os.remove(archive_path)
            complete_marker = archive_path + ".complete"
            if os.path.exists(complete_marker):
                os.remove(complete_marker)
            print(f"Cleaned up archive to save disk space: {archive_path}")
    # Check 3: Does a partial archive file already exist (> 50MB) in stream/selective mode?
    elif os.path.exists(archive_path) and os.path.getsize(archive_path) > 50 * 1024 * 1024:
        print(f"\nFound existing archive file: {archive_path} ({os.path.getsize(archive_path) / (1024**2):.1f} MB)")
        print("Attempting extraction directly from available bytes...")
        extracted, completed_cleanly = extract_volumes(archive_path, dest_dir, max_volumes=args.max_extract)
        if not extract_all and extracted >= args.max_extract:
            print(f"[SUCCESS] Extracted all {args.max_extract} required volumes from existing archive!")
        elif extract_all and completed_cleanly:
            print(f"[SUCCESS] Extracted all {extracted} volumes from existing archive!")
        else:
            remaining = 0 if extract_all else max(1, args.max_extract - extracted)
            print(f"Extracted {extracted} volumes. Streaming remaining from URL...")
            stream_download_and_extract(url, dest_dir, max_volumes=remaining)
    # Check 4: Fast Stream Extraction (Default)
    else:
        stream_download_and_extract(url, dest_dir, max_volumes=args.max_extract)

    print("\n" + "=" * 65)
    print(" FastMRI Knee Data Ready for Experiments ")
    print("=" * 65)
    print(f" Data Directory: {dest_dir}")
    print(" To launch the first experiment run:")
    print(f"   python scripts/prepare_fastmri_knee.py --data-dir {dest_dir}")
    print("   python scripts/run_first_experiment.py --config configs/knee_first_run.yaml")
    print("=" * 65)


if __name__ == "__main__":
    main()
