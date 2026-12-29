#!/usr/bin/env python3
"""Phone path from the camera pictures of a dataset (structure from motion, COLMAP, runs locally). path3d.py [id]
Writes datasets/<id>/sfm/ (sparse model, points) and path.csv in arbitrary scale; the scale comes later from sonar and motion sensors."""
from common_paths import DATA
import sys, time, shutil
import numpy as np, pycolmap, dataset
def main(id=None):
    d = dataset.load(id); D = d["dir"]; W = D/"sfm"; W.mkdir(exist_ok=True); db = W/"db.db"; t0 = time.time(); say = lambda *a: print(f"{time.time()-t0:5.0f}s", *a, flush=True)
    if not db.exists():
        o = pycolmap.ImageReaderOptions(); o.camera_model = "SIMPLE_RADIAL"; e = pycolmap.FeatureExtractionOptions(); e.num_threads = 5; e.sift.max_num_features = 3000
        pycolmap.extract_features(W/"tmp.db", D/"frames", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=o, extraction_options=e); say("features")
        names = sorted(p.name for p in (D/"frames").glob("*.jpg")); n = len(names); P = {(i, i+k) for i in range(n) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24) if i+k < n} | {(i, j) for i in range(0, n, 6) for j in range(i+24, n, 6)}
        (W/"pairs.txt").write_text("\n".join(f"{names[a]} {names[b]}" for a, b in sorted(P))); m = pycolmap.FeatureMatchingOptions(); m.num_threads = 5; q = pycolmap.ImportedPairingOptions(); q.match_list_path = W/"pairs.txt"
        pycolmap.match_image_pairs(W/"tmp.db", matching_options=m, pairing_options=q); (W/"tmp.db").rename(db); say("matched", len(P), "pairs")
    o = pycolmap.GlobalPipelineOptions(); o.num_threads = 5; (W/"global").mkdir(exist_ok=True); shutil.copy(db, W/"work.db")   # global mapping: keeps the whole walk in one model
    M = pycolmap.global_mapping(W/"work.db", D/"frames", W/"global", options=o); (W/"work.db").unlink()
    for k, r in M.items(): say("model", k, r.summary().replace("\n", " | "))
    r = max(M.values(), key=lambda r: r.num_reg_images()); r.write(W/"global"); rows = []
    for im in r.images.values():
        if im.has_pose: T = im.cam_from_world(); R = T.rotation.matrix().T; rows.append([int(im.name[:5]), *(-R@T.translation), *R.ravel()])
    rows.sort(); np.savetxt(W/"path.csv", rows, delimiter=",", header="frame,x,y,z,r00..r22 (world from camera)", fmt="%.8g"); say("camera", list(r.cameras.values())[0]); say("path for", len(rows), "of", len(d["frames"]), "pictures")
main(*sys.argv[1:2])
