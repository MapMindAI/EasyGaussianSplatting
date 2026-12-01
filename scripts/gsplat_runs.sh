#!/usr/bin/env bash
# Helpers for scripts over finished training runs. Source it; don't execute it.

# Prints a run directory's final checkpoint, or nothing. Checkpoints are only
# written at the last step, so one means the run finished.
latest_checkpoint() {
  ls -v "${1%/}"/ckpts/ckpt_*_rank0.pt 2>/dev/null | tail -n 1 || true
}

# Prints "PSNR / SSIM / LPIPS  <path>" for each of the given stats files that exists.
print_scores() {
  python3 - "$@" <<'EOF'
import json, os, sys
for path in sys.argv[1:]:
    if os.path.isfile(path):
        print("{psnr:.2f} / {ssim:.3f} / {lpips:.3f}  {path}".format(path=path, **json.load(open(path))))
EOF
}
