import os
import cv2
import h5py
import numpy as np
import torch
import sys
import open3d as o3d
import pandas as pd

sys.path.append(os.path.abspath("E:/AdelaiDepth-main/LeReS/Train"))
from torchvision.transforms import transforms
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc

from lib.utils.logging import setup_logging, SmoothedValue
from lib.models.multi_depth_model_auxiv2 import RelDepthModel
from lib.utils.net_tools import load_ckpt
from lib.utils.evaluate_depth_error import evaluate_rel_err, recover_metric_depth
from lib.configs.config import cfg
from tools.parse_arg_test import TestOptions

logger = setup_logging(__name__)

# ===============================
# ฟังก์ชันปรับภาพ
# ===============================
def scale_torch(img, scale):
    img = np.transpose(img, (2, 0, 1))
    img = img.astype(np.float32) / scale
    img = torch.from_numpy(img.copy())
    
    if img.shape[0] == 3:
        img = transforms.Normalize([0.485, 0.456, 0.406],
                                    [0.229, 0.224, 0.225])(img)
    
    return img

def load_images_and_depths(image_folder, depth_folder):
    rgbs, depths = [], []

    for file_name in sorted(os.listdir(image_folder)):
        if not file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        image_path = os.path.join(image_folder, file_name)
        depth_path = os.path.join(
            depth_folder,
            os.path.splitext(file_name)[0] + '.h5'
        )

        if not os.path.isfile(depth_path):
            print(f"Warning: Missing depth file for {file_name}")
            continue

        # อ่าน RGB (ขนาดดั้งเดิม)
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # อ่าน GT depth (ขนาดดั้งเดิม)
        with h5py.File(depth_path, 'r') as hf:
            depth = np.array(hf['depth'])

        rgbs.append(img)
        depths.append(depth)

    # หมายเหตุ: แต่ละรูปอาจคนละขนาด -> np.array จะเป็น dtype=object ซึ่งใช้ index ได้ปกติ
    return np.array(rgbs, dtype=object), np.array(depths, dtype=object)


# ===============================
# ฟังก์ชันบันทึก point cloud เป็น .ply
# ===============================
def save_pointcloud_ply(pred_depth, rgb_image, save_dir, filename):
    """
    บันทึก point cloud จาก depth + RGB เป็นไฟล์ .ply
    """
    os.makedirs(save_dir, exist_ok=True)
    h, w = pred_depth.shape
    fx = fy = w / (2 * np.tan(np.deg2rad(82.37) / 2))  # สมมติ FOV=82.37 องศา
    cx, cy = w / 2, h / 2

    # คำนวณพิกัด 3D
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    X = (xs - cx) * pred_depth / fx
    Y = - (ys - cy) * pred_depth / fy
    Z = pred_depth
    points = np.stack((X, Y, Z), axis=-1).reshape(-1, 3)
    if rgb_image.shape[:2] != pred_depth.shape:
        rgb_image = cv2.resize(rgb_image, (w, h), interpolation=cv2.INTER_NEAREST)
    colors = rgb_image.reshape(-1, 3) / 255.0

    # สร้าง point cloud ด้วย Open3D
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # บันทึก .ply
    ply_path = os.path.join(save_dir, filename)
    o3d.io.write_point_cloud(ply_path, pcd)
    print(f"Point cloud saved to {ply_path}")

from sklearn.neighbors import NearestNeighbors

def get_intrinsics(w, h, fov_deg=82.37):
    """คำนวณ fx, fy, cx, cy จาก FOV แนวนอน (deg)"""
    fx = fy = w / (2.0 * np.tan(np.deg2rad(fov_deg) * 0.5))
    cx, cy = w / 2.0, h / 2.0
    return fx, fy, cx, cy

def depth_to_points(depth, fx, fy, cx, cy):
    """
    แปลง depth (HxW) -> จุด 3D (N,3) ในกล้องคาร์ทีเซียน
    ละทิ้งพิกเซล depth<=0 หรือ nan
    """
    h, w = depth.shape
    mask = np.isfinite(depth) & (depth > 0)
    if not np.any(mask):
        return np.empty((0, 3), dtype=np.float32)

    ys, xs = np.where(mask)
    z = depth[ys, xs].astype(np.float32)
    x = (xs - cx) * z / fx
    y = -(ys - cy) * z / fy  # แกนภาพลงเป็นบวก -> คอนเวนชัน y ขึ้นเป็นบวก จึงใส่ลบ
    pts = np.stack([x, y, z], axis=-1)
    return pts

def rmse_depth(pred_depth, gt_depth):
    """
    RMSE บน depth map โดยใช้ valid mask จาก GT
    """
    valid = np.isfinite(gt_depth) & (gt_depth > 1e-8)
    if not np.any(valid):
        return np.nan
    diff = (pred_depth[valid] - gt_depth[valid]).astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))

def chamfer_distance(pts_a, pts_b, max_points=50000, squared=True):
    """
    Chamfer Distance แบบ symmetric:
      CD = mean_{a in A} min_{b in B} ||a-b||^2  +  mean_{b in B} min_{a in A} ||b-a||^2
    - ถ้า squared=False จะใช้ L2 (ถอดราก) ก่อนเฉลี่ย
    - subsample สูงสุดฝั่งละ max_points เพื่อความเร็ว/หน่วยความจำ
    """
    def _subsample(pts, n):
        if len(pts) <= n:
            return pts
        idx = np.random.choice(len(pts), n, replace=False)
        return pts[idx]

    if len(pts_a) == 0 or len(pts_b) == 0:
        return np.nan

    A = _subsample(pts_a, max_points)
    B = _subsample(pts_b, max_points)

    # A -> B
    nn_b = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(B)
    d_ab, _ = nn_b.kneighbors(A, return_distance=True)
    # B -> A
    nn_a = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(A)
    d_ba, _ = nn_a.kneighbors(B, return_distance=True)

    if squared:
        cd = float(np.mean(d_ab**2) + np.mean(d_ba**2))
    else:
        cd = float(np.mean(d_ab) + np.mean(d_ba))
    return cd

def compute_absrel(refined_np, gt_depth):
    """คำนวณ AbsRel ต่อภาพด้วย valid mask ของ GT"""
    valid = np.isfinite(gt_depth) & (gt_depth > 0)
    if not np.any(valid):
        return np.nan
    pd = refined_np[valid].astype(np.float64)
    gt = gt_depth[valid].astype(np.float64)
    return float(np.mean(np.abs(pd - gt) / np.maximum(gt, 1e-8)))


# ===============================
# Main Script
# ===============================
if __name__ == '__main__':
    test_args = TestOptions().parse()
    test_args.thread = 1
    test_args.batchsize = 1

    model = RelDepthModel()
    model.eval()

    if test_args.load_ckpt:
        load_ckpt(test_args, model)
    
    model.cuda()
    model = torch.nn.DataParallel(model)

    image_folder = "E:/AdelaiDepth-main/LeReS/Train/datasets/megadepth/images"
    depth_folder = "E:/AdelaiDepth-main/LeReS/Train/datasets/megadepth/depths"
    rgbs, depths = load_images_and_depths(image_folder, depth_folder)

    test_datasize = rgbs.shape[0]
    logger.info('{:>15}: {:<30}'.format('test_data_size', test_datasize))

    smoothed_criteria = {key: SmoothedValue(test_datasize) for key in
                         ['err_absRel', 'err_squaRel', 'err_rms', 'err_silog',
                          'err_logRms', 'err_silog2', 'err_delta1', 'err_delta2',
                          'err_delta3', 'err_log10', 'err_whdr']}

    all_preds = []
    all_targets = []
    rmse_list = []
    cd_list = []
    per_image_idx = []
    absrel_list = []     # AbsRel ต่อภาพ


    # โฟลเดอร์รวม
    ply_dir = os.path.join(cfg.ROOT_DIR, './generated_pointclouds')
    ply_dir_gt = os.path.join(cfg.ROOT_DIR, './generated_pointclouds_gt')
    os.makedirs(ply_dir, exist_ok=True)
    os.makedirs(ply_dir_gt, exist_ok=True)

    # โฟลเดอร์ย่อยตาม AbsRel (ต่ำ/กลาง/สูง)
    absrel_dir_low  = os.path.join(ply_dir, 'absrel_low')   # ดี: absrel < T_LOW
    absrel_dir_mid  = os.path.join(ply_dir, 'absrel_mid')   # ปานกลาง: T_LOW ≤ absrel < T_HIGH
    absrel_dir_high = os.path.join(ply_dir, 'absrel_high')  # แย่: absrel ≥ T_HIGH
    os.makedirs(absrel_dir_low,  exist_ok=True)
    os.makedirs(absrel_dir_mid,  exist_ok=True)
    os.makedirs(absrel_dir_high, exist_ok=True)

    # เกณฑ์แบ่ง (แก้ได้ตาม dataset/มาตรฐานงาน)
    ABSREL_T_LOW  = 0.15
    ABSREL_T_HIGH = 0.20


    for i in range(test_datasize):
        if i % 100 == 0:
            logger.info(f'Processing: {i} / {test_datasize}')

        rgb = rgbs[i]
        depth = depths[i]
        if depth is None:
            continue

        if rgb.shape[-1] != 3:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)

        rgb_resize = cv2.resize(rgb, (448, 448))
        img_torch = scale_torch(rgb_resize, 255).unsqueeze(0).cuda()
        
        with torch.no_grad():
            out = model.module({'rgb': img_torch}, is_train=False)
            pred_depth   = out['decoder']        # main depth
            aux_depth    = out['auxi']           # auxiliary depth
            refined_depth = out['refined_depth'] # refined (main + residual)
            delta_depth   = out['delta_depth']   # residual
        
        h, w = depth.shape
        pred_depth_resize = cv2.resize(pred_depth.cpu().numpy().squeeze(), (w, h))
        pred_depth_metric = recover_metric_depth(pred_depth_resize.astype(np.float32), depth.astype(np.float32))
        
        to_np = lambda t: cv2.resize(t.cpu().numpy().squeeze(), (w, h))
        aux_depth_r = to_np(aux_depth)
        refined_depth_r = to_np(refined_depth)
        delta_depth_r = to_np(delta_depth)

        aux_np      = recover_metric_depth(aux_depth_r,depth)
        refined_np  = recover_metric_depth(refined_depth_r.astype(np.float32), depth.astype(np.float32))
        delta_np    = recover_metric_depth(delta_depth_r, depth)

        # ... หลังจากได้ pred_depth_metric แล้ว ...
        smoothed_criteria = evaluate_rel_err(refined_np, depth, smoothed_criteria)

        # ---------- AbsRel ต่อภาพ ----------
        absrel_i = compute_absrel(refined_np, depth)

        # ---------- RMSE บน depth ----------
        rmse_val = rmse_depth(refined_np, depth)
        rmse_list.append(rmse_val)

        # ---------- Chamfer Distance ----------
        fx, fy, cx, cy = get_intrinsics(w, h, fov_deg=82.37)
        pts_pred = depth_to_points(refined_np, fx, fy, cx, cy)
        pts_gt   = depth_to_points(depth,             fx, fy, cx, cy)
        cd_val = chamfer_distance(pts_pred, pts_gt, max_points=50000, squared=True)
        cd_list.append(cd_val)

        all_preds.append(refined_np.flatten())
        all_targets.append(depth.flatten())
        per_image_idx.append(i)
        absrel_list.append(absrel_i)
       
        model_name = test_args.load_ckpt.split('/')[-1].split('.')[0]
        image_dir = os.path.join(cfg.ROOT_DIR, './evaluation', cfg.MODEL.ENCODER, model_name + '_nyu_aux')
        os.makedirs(image_dir, exist_ok=True)
        img_name = f'{i:04d}.png'

        plt.imsave(os.path.join(image_dir, img_name.replace('.png','_aux.png')),
                np.squeeze(aux_np), cmap='rainbow')
        plt.imsave(os.path.join(image_dir, img_name.replace('.png','_refined.png')),
                np.squeeze(refined_np), cmap='rainbow')
        ### ล่าสุด
        plt.imsave(os.path.join(image_dir, img_name.replace('.png', '_pred.png')),
                   pred_depth_metric, cmap='rainbow')
        cv2.imwrite(os.path.join(image_dir, img_name.replace('.png', '_rgb.png')),
                    np.squeeze(rgb)[:, :, ::-1])
        plt.imsave(os.path.join(image_dir, img_name.replace('.png', '_gt.png')),
                   np.squeeze(depth), cmap='rainbow')

        # สำหรับ delta (ค่าอาจบวก/ลบ) ให้ normalize เป็น 0-centered เพื่อมองเห็นทิศทาง
        d = delta_np.astype(np.float32)
        d = (d - np.nanmean(d)) / (np.nanstd(d) + 1e-8)   # z-score เพื่อ visualization
        plt.imsave(os.path.join(image_dir, img_name.replace('.png','_delta.png')),
                np.squeeze(d), cmap='rainbow')


        # # Save point cloud as .ply
        save_pointcloud_ply(refined_np, rgb, ply_dir, f"pointcloud_{i:04d}.ply")

        # # Save ground truth depth point cloud
        save_pointcloud_ply(depth, rgb, ply_dir_gt, f"gt_pointcloud_{i:04d}.ply") #บรรทัดนี้เพิ่มgtมา
        # ชื่อไฟล์
        pc_pred_name = f"pointcloud_{i:04d}.ply"
        pc_gt_name   = f"gt_pointcloud_{i:04d}.ply"

        # เลือกโฟลเดอร์ตาม AbsRel
        if np.isnan(absrel_i):
            # ถ้าไม่มี valid GT → ส่งเข้า mid เป็นค่าเริ่มต้น หรือจะทำโฟลเดอร์ "unknown" ก็ได้
            out_dir = absrel_dir_mid
        elif absrel_i < ABSREL_T_LOW:
            out_dir = absrel_dir_low
        elif absrel_i < ABSREL_T_HIGH:
            out_dir = absrel_dir_mid
        else:
            out_dir = absrel_dir_high

        # # เซฟ point cloud (pred) ตามกลุ่ม AbsRel
        save_pointcloud_ply(refined_np, rgb, out_dir, pc_pred_name)

        # # (คงเดิม) เซฟ GT ไว้โฟลเดอร์รวม GT
        save_pointcloud_ply(depth, rgb, ply_dir_gt, pc_gt_name)

        

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    valid_rmse = [v for v in rmse_list if np.isfinite(v)]
    valid_cd   = [v for v in cd_list if np.isfinite(v)]
        # ===== DataFrame ของ per-image metrics =====
    df = pd.DataFrame({
        "idx": per_image_idx,
        "absrel": absrel_list,
        "rmse": rmse_list[:len(per_image_idx)],
        "chamfer": cd_list[:len(per_image_idx)],
    })

    df = df.replace([np.inf, -np.inf], np.nan).dropna(how="any")


    out_dir_plot = os.path.join(cfg.ROOT_DIR, "per_metric_boxplots_model_aux")
    os.makedirs(out_dir_plot, exist_ok=True)

    # ===== หา outliers ด้วย IQR rule (1.5*IQR) =====
    def iqr_outlier_mask(s: pd.Series, k: float = 1.5):
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        return (s < lower) | (s > upper), lower, upper

    outlier_rows = []

    for col in ["absrel", "rmse", "chamfer"]:
        # ใช้เฉพาะแถวที่มีค่านี้ไม่ใช่ NaN
        mask_valid = df[col].replace([np.inf, -np.inf], np.nan).notna()
        s = df.loc[mask_valid, col].astype(float)
        mask, low, up = iqr_outlier_mask(s, k=1.5)
        idx_out = df.loc[s.index[mask], "idx"].tolist()
        vals_out = s.loc[mask].tolist()
        print(f"[IQR] {col}: lower={low:.6f}, upper={up:.6f}, outliers={len(idx_out)}")
        if idx_out:
            print(f"  -> indices: {idx_out[:50]}{' ...' if len(idx_out)>50 else ''}")
        for i_, v_ in zip(idx_out, vals_out):
            outlier_rows.append({"metric": col, "idx": i_, "value": float(v_)})

    # รวม outliers ทั้งหมด (unique idx)
    out_any = sorted(set(r["idx"] for r in outlier_rows))
    print(f"[IQR] total unique outlier images across metrics: {len(out_any)}")

    # บันทึกเป็น CSV ไว้ตรวจย้อน
    out_csv = os.path.join(cfg.ROOT_DIR, "metric_outliers_iqr_model_aux.csv")
    pd.DataFrame(outlier_rows).to_csv(out_csv, index=False)
    print(f"[IQR] saved outliers CSV -> {out_csv}")
    # ===============================
    # Extract/copy outlier images
    # ===============================
    import shutil
    from pathlib import Path

    # 1) เตรียมเส้นทางต้นทางของภาพที่เซฟไว้ตอนประเมิน
    #    ใช้ชื่อเหมือนในลูป (model_name + '_nyu')
    try:
        model_name = test_args.load_ckpt.split('/')[-1].split('.')[0]
    except Exception:
        model_name = "model"
    src_eval_dir = os.path.join(cfg.ROOT_DIR, './evaluation', cfg.MODEL.ENCODER, model_name + '_nyu')

    # 2) โฟลเดอร์ปลายทาง
    outlier_root = os.path.join(cfg.ROOT_DIR, 'outliers_model_aux')
    dst_any      = os.path.join(outlier_root, 'any')        # รวมทุก metric (unique)
    dst_absrel   = os.path.join(outlier_root, 'absrel')
    dst_rmse     = os.path.join(outlier_root, 'rmse')
    dst_chamfer  = os.path.join(outlier_root, 'chamfer')
    for d in [dst_any, dst_absrel, dst_rmse, dst_chamfer]:
        os.makedirs(d, exist_ok=True)

    # 3) ไฟล์ suffix ที่ต้องการคัดลอกต่อภาพ (แก้ไขได้ตามที่คุณเซฟไว้จริง)
    SUFFIXES = ['_rgb.png']
    # ถ้ามีไฟล์อื่นที่อยากคัดลอก เช่น .ply ให้เพิ่มในลิสต์ได้ เช่น: '_pred.ply', '_aux.ply', ...

    def copy_assets_for_index(idx: int, dst_dir: str):
        idx_str = f"{idx:04d}"
        copied_any = False
        for suf in SUFFIXES:
            fname = f"{idx_str}{suf}"          # เช่น 0001_rgb.png
            src_path = os.path.join(src_eval_dir, fname)
            if os.path.isfile(src_path):
                # คัดลอกเป็นไฟล์ตรง ๆ ใน dst_dir
                shutil.copy2(src_path, os.path.join(dst_dir, fname))
                copied_any = True
        if not copied_any:
            print(f"[WARN] No files found to copy for idx {idx_str} in {src_eval_dir}")

    # 4) แตก outliers ตาม metric จาก outlier_rows (ที่คุณสร้างไว้แล้ว)
    #    outlier_rows: list[ {'metric': col, 'idx': i_, 'value': v_, ...} ]
    metric_to_indices = {'absrel': set(), 'rmse': set(), 'chamfer': set()}
    for r in outlier_rows:
        m = r['metric']
        if m in metric_to_indices:
            metric_to_indices[m].add(int(r['idx']))

    # 5) คัดลอกตาม metric
    for idx in sorted(metric_to_indices['absrel']):
        copy_assets_for_index(idx, dst_absrel)
    for idx in sorted(metric_to_indices['rmse']):
        copy_assets_for_index(idx, dst_rmse)
    for idx in sorted(metric_to_indices['chamfer']):
        copy_assets_for_index(idx, dst_chamfer)

    # 6) คัดลอกแบบรวม unique ทั้งหมด
    for idx in out_any:
        copy_assets_for_index(int(idx), dst_any)

    # 7) เซฟสรุป mapping -> CSV เผื่อดูย้อน
    summary_rows = []
    for met, sidx in metric_to_indices.items():
        for i in sorted(sidx):
            summary_rows.append({'metric': met, 'idx': i})
    summary_csv = os.path.join(outlier_root, 'outlier_index_aux.csv')
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    # ===============================
    # BOX + 5-number summary สำหรับรุ่น: AuxiNetV2 (Our)
    # ===============================
    MODEL_LABEL ="PostDepthModel + AuxiNetV2 (Our)"

    def five_number_summary_and_plot(metric_name: str):
        # เตรียมซีรีส์แบบ numeric/clean
        s = pd.to_numeric(df[metric_name].replace([np.inf, -np.inf], np.nan)).dropna().astype(float)
        if len(s) == 0:
            print(f"[SUMMARY] {MODEL_LABEL} :: {metric_name} -> no valid data")
            return

        # 5-number summary
        q1  = s.quantile(0.25)
        med = s.quantile(0.50)
        q3  = s.quantile(0.75)
        mn  = s.min()
        mx  = s.max()
        iqr = q3 - q1

        # Whisker (1.5×IQR) และ outliers ตามนิยาม boxplot
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        # whisker ต่ำ/สูง คือค่าที่อยู่ใกล้ Q1/Q3 ที่สุดแต่ยังอยู่ในช่วง [lower, upper]
        whisker_low  = s[s >= lower].min() if not s[s >= lower].empty else mn
        whisker_high = s[s <= upper].max() if not s[s <= upper].empty else mx

        # หา outliers “จากกราฟ” (นอกช่วง whisker)
        outlier_mask = (df[metric_name] < lower) | (df[metric_name] > upper)
        out_idx = df.loc[outlier_mask.fillna(False), "idx"].astype(int).tolist()

        # พิมพ์สรุป
        print(f"\n===== {MODEL_LABEL} :: {metric_name.upper()} =====")
        print(f"minimum : {mn:.6f}")
        print(f"Q1      : {q1:.6f}")
        print(f"median  : {med:.6f}")
        print(f"Q3      : {q3:.6f}")
        print(f"maximum : {mx:.6f}")
        print(f"whisker : [{whisker_low:.6f}, {whisker_high:.6f}]  (1.5×IQR)")
        print(f"outliers: {len(out_idx)} samples")
        if out_idx:
            print(f"  indices (first 50): {out_idx[:50]}")

        # วาดและบันทึก boxplot พร้อมชื่อกราฟตามที่ขอ
        plt.figure(figsize=(6, 5))
        plt.boxplot(s.values, showfliers=True)
        plt.title(f"{MODEL_LABEL} — {metric_name.upper()}")
        plt.ylabel(metric_name.upper())
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        ax = plt.gca()
        if (metric_name.lower() == "rmse" 
            and MODEL_LABEL.startswith("PostDepthModel + AuxiNetV2")):
            ax.set_ylim(0.0, 6.0)                           # ให้ y ถึง 6
            ax.set_yticks(np.arange(0.0, 6.0 + 1e-9, 1))  # tick ทุก 0.5 (หรือ 1.0 ตามชอบ)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir_plot, f"box_{metric_name}_auxinetv2.png"), dpi=160)
        plt.close()

    # เรียกใช้งานกับทุก metric ที่สนใจ
    for met in ["absrel", "rmse", "chamfer"]:
        five_number_summary_and_plot(met)


    print(f"[OUTLIERS] Copied per-metric outliers to: {outlier_root}")
    print(f"[OUTLIERS]  - any:      {dst_any}")
    print(f"[OUTLIERS]  - absrel:   {dst_absrel}")
    print(f"[OUTLIERS]  - rmse:     {dst_rmse}")
    print(f"[OUTLIERS]  - chamfer:  {dst_chamfer}")
    print(f"[OUTLIERS] Summary CSV -> {summary_csv}")
    print("============== DEPTH RMSE ==============")
    if len(valid_rmse):
        print(f"RMSE (avg over images): {np.mean(valid_rmse):.6f}")
    else:
        print("RMSE: No valid frames")

    print("============== CHAMFER DISTANCE =========")
    if len(valid_cd):
        print(f"Chamfer Distance (symmetric, squared) avg: {np.mean(valid_cd):.6f}")
    else:
        print("Chamfer Distance: No valid frames")


    depth_threshold = 15
    binary_targets = (all_targets < depth_threshold).astype(int)

    precision, recall, thresholds = precision_recall_curve(binary_targets, all_preds)
    auc_score = auc(recall, precision)

    print(f"############### PRECISION: {precision.mean()}")
    print(f"############### RECALL: {recall.mean()}")
    print(f"############### PRECISION-RECALL AUC: {auc_score}")



    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, marker='.', label=f'PR Curve (AUC={auc_score:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid()
    plt.show()

    for key in smoothed_criteria.keys():
        print(f"############### {key.upper()} ERROR: {smoothed_criteria[key].GetGlobalAverageValue()}")