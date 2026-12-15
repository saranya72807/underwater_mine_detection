import json, os
from pathlib import Path
import cv2, numpy as np, timm, torch, torch.nn.functional as F
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("m45", Path("45_rgb_anti_overfit_heldout.py"))
m45 = module_from_spec(spec); spec.loader.exec_module(m45)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = m45.CKPT_DIR / f"fastvit_rgb_strict_heldout_{m45.HELDOUT}.pth"
model = timm.create_model(m45.MODEL_NAME, pretrained=False, num_classes=m45.NUM_CLASSES).to(dev)
model.load_state_dict(torch.load(ckpt, map_location=dev))
model.eval()

by_rec = m45.collect_rgb_by_recording()
all_corr, all_tot = 0, 0

print("=" * 72)
for rec, items in sorted(by_rec.items()):
    xs = np.stack([m45.load_rgb_crop(p) for p, _ in items])
    ys = np.array([c for _, c in items], dtype=np.int64)
    preds = []
    with torch.no_grad():
        for s in range(0, len(ys), 32):
            e = min(s + 32, len(ys))
            p = F.softmax(model(m45.to_tensor(xs[s:e], dev)), dim=-1).argmax(-1).cpu().numpy()
            preds.append(p)
    pr = np.concatenate(preds)
    corr = int((pr == ys).sum())
    tot = len(ys)
    all_corr += corr
    all_tot += tot
    tag = " [HELD-OUT]" if rec == m45.HELDOUT else ""
    print(f"{rec:22s} | {corr:4d}/{tot:4d} ({corr/max(tot,1)*100:6.2f}%){tag}")

print("-" * 72)
print(f"Overall Across All Recordings: {all_corr}/{all_tot} ({all_corr/max(all_tot,1)*100:.2f}%)")
print("=" * 72)
