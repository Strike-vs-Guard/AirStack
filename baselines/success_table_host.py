"""PixelHJ scripts/analysis/success_table.py on a host without jax: run with filtered_teleop's jax / hj_reachability stand-ins (host without jax)."""
import os, runpy, sys
root = os.environ.get("PIXELHJ", os.path.expanduser("~/Development/PixelHJ"))
sys.path.insert(0, os.path.join(root, "scripts", "airstack"))
from filtered_teleop import import_pixelhj
import_pixelhj(root)
sys.argv = [os.path.join(root, "scripts/analysis/success_table.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
