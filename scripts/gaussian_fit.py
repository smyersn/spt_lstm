import sys
import numpy as np
import pandas as pd
from tifffile import imread
from scipy.optimize import least_squares
from sklearn.cluster import DBSCAN

def gaussian2d(xy, amp, x0, y0, sigma_x, sigma_y, theta=0):
    """
    Return flattened 2D Gaussian evaluated at xy (shape (2, N)).
    We ignore rotation (theta) for simplicity and assume theta=0 => axis-aligned Gaussian.
    xy: (2, N) -> [X.ravel(), Y.ravel()]
    """
    x, y = xy
    gx = np.exp(-0.5 * ((x - x0)**2 / sigma_x**2 + (y - y0)**2 / sigma_y**2))
    return amp * gx

def build_multi_gaussian_model(params, xy, npeaks):
    """
    params: [bg, bg_slope_x, bg_slope_y, then for each peak: amp, x0, y0, sigma]
      (I prefer a constant background + optional tilt — but you can drop tilt).
    """
    bg = params[0]
    # optional tilt (linear background) - commented out if you want constant background only
    # bg_sx = params[1]; bg_sy = params[2]
    # model = bg + bg_sx * X + bg_sy * Y
    model = bg * np.ones_like(xy[0])

    offset = 1  # start index of peaks in params
    for i in range(npeaks):
        amp = params[offset + i * 4 + 0]
        x0  = params[offset + i * 4 + 1]
        y0  = params[offset + i * 4 + 2]
        sigma = params[offset + i * 4 + 3]
        model = model + gaussian2d(xy, amp, x0, y0, sigma, sigma)
    return model

def residuals(params, xy, data, npeaks):
    model = build_multi_gaussian_model(params, xy, npeaks)
    return (model - data).ravel()

# ---------- Main pipeline ----------
def fit_cluster_roi(image, coords_px, roi_margin=5, psf_sigma_guess=1.5,
                    min_sigma=0.5, max_sigma=4.0, fit_background=True):
    """
    Fit sum of Gaussians in a small ROI containing coordinates coords_px.
    image: full image (2D)
    coords_px: array-like of shape (M,2) giving (x, y) in pixel coordinates (same indexing as image: x=col, y=row)
    roi_margin: extra pixels around min/max coords
    Returns: list of fit dicts for each peak in the cluster
    """
    # compute bounding box (in image pixel coords: x=cols, y=rows)
    xs = np.array([c[0] for c in coords_px])
    ys = np.array([c[1] for c in coords_px])
    x0 = int(np.floor(xs.min() - roi_margin))
    x1 = int(np.ceil(xs.max() + roi_margin))
    y0 = int(np.floor(ys.min() - roi_margin))
    y1 = int(np.ceil(ys.max() + roi_margin))
    # clamp to image
    x0 = max(0, x0); y0 = max(0, y0)
    x1 = min(image.shape[1]-1, x1); y1 = min(image.shape[0]-1, y1)

    roi = image[y0:y1+1, x0:x1+1].astype(float)
    ny, nx = roi.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    # xy coordinates in full-image pixel coordinates
    XY = np.vstack((X.ravel(), Y.ravel()))
    # convert cluster coords to ROI local coords
    local_coords = np.array([[x - x0, y - y0] for x, y in coords_px])

    npeaks = local_coords.shape[0]

    # initial parameter vector
    # [bg, (bg_sx, bg_sy optional), (amp_i, x0_i, y0_i, sigma_i)*npeaks]
    bg0 = np.median(roi.ravel())
    params0 = [bg0]
    for (cx, cy) in local_coords:
        # amplitude guess: max of small patch around coordinate minus bg
        cx_i = int(np.clip(np.round(cx), 0, nx-1))
        cy_i = int(np.clip(np.round(cy), 0, ny-1))
        patch = roi[max(0,cy_i-1):min(ny,cy_i+2), max(0,cx_i-1):min(nx,cx_i+2)]
        amp0 = max(patch.max() - bg0, 1.0)
        params0 += [amp0, cx, cy, psf_sigma_guess]

    params0 = np.array(params0)

    # set bounds
    lb = []
    ub = []
    lb.append(0.0)  # bg >= 0
    ub.append(np.inf)
    for i in range(npeaks):
        lb += [0.0, 0.0, 0.0, min_sigma]  # amp, x, y, sigma
        ub += [np.inf, nx-1, ny-1, max_sigma]
    lb = np.array(lb); ub = np.array(ub)

    # do the fit
    try:
        res = least_squares(residuals, params0, bounds=(lb, ub), args=(XY, roi.ravel(), npeaks), verbose=0)
    except Exception as e:
        print("Fit failed:", e)
        return None

    fitted = res.x
    out_list = []
    offset = 1
    for i in range(npeaks):
        amp = fitted[offset + i*4 + 0]
        x_loc = fitted[offset + i*4 + 1] + x0   # back to full-image coords
        y_loc = fitted[offset + i*4 + 2] + y0
        sigma = fitted[offset + i*4 + 3]
        out_list.append({
            "amp": float(amp),
            "x": float(x_loc),
            "y": float(y_loc),
            "sigma": float(sigma),
            "cluster_bbox": (x0, y0, x1, y1),
            "success": res.success,
            "cost": float(res.cost),
            "residual_norm": float(np.linalg.norm(res.fun)),
            "message": res.message
        })
    return out_list

def cluster_and_fit(image, coords, eps=5, min_samples=2, roi_margin=5, **fit_kwargs):
    """
    coords: N x 2 array of (x, y) in pixel coords (x=col, y=row)
    eps: clustering radius in pixels (DBSCAN)
    Returns: DataFrame of fitted peaks
    """
    if len(coords) == 0:
        return pd.DataFrame()

    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(coords)
    labels = clustering.labels_
    unique_labels = [lab for lab in np.unique(labels) if lab != -1]  # -1 = noise, but treat noise as singletons later

    results = []
    for lab in unique_labels:
        idx = np.where(labels == lab)[0]
        cluster_coords = coords[idx]
        fit_res = fit_cluster_roi(image, cluster_coords, roi_margin=roi_margin, **fit_kwargs)
        if fit_res:
            # append and tag each returned peak with cluster id
            for fr in fit_res:
                fr['cluster_label'] = int(lab)
                results.append(fr)

    # handle noise points (label == -1) as single-peak fits
    noise_idx = np.where(labels == -1)[0]
    for i in noise_idx:
        single = coords[i:i+1]
        fit_res = fit_cluster_roi(image, single, roi_margin=roi_margin, **fit_kwargs)
        if fit_res:
            for fr in fit_res:
                fr['cluster_label'] = -1
                results.append(fr)

    return pd.DataFrame(results)

def mask_zero(counts):
    counts[np.abs(counts) == 0] = np.nan
    return counts

if __name__ == "__main__": 
    long_tiff_path = sys.argv[1]
    short_tiff_path = sys.argv[2]
    csv_path = sys.argv[3]
    
    # Load utrack CSV and add two columns for new integrated intensities
    df = pd.read_csv(csv_path)
    df["Integrated_long"] = 0.0
    df["Integrated_short"] = 0.0
    long_image = imread(long_tiff_path)
    short_image = imread(short_tiff_path)
    
    # Get frames from CSV
    frames = np.sort(pd.unique(df['T']))
    
    for frame in frames:
        # Get coordinates and TIFF image for frame
        frame_subset = df[df["T"] == frame]
        frame_coords = frame_subset[["X", "Y"]].to_numpy()
        indices = frame_subset.index.to_numpy()
        long_tiff_frame = long_image[frame-1]
        short_tiff_frame = short_image[frame-1]

        # Gaussian fit
        long_df = cluster_and_fit(long_tiff_frame,
                                frame_coords)
        short_df = cluster_and_fit(short_tiff_frame,
                                frame_coords)
        
        # Save intensities
        df.loc[indices, "Integrated_long"] = long_df['amp'].values
        df.loc[indices, "Integrated_short"] = short_df['amp'].values
        
        save_path = csv_path.replace("_utrack_", "_integrated_")

        df.to_csv(save_path, index=False)