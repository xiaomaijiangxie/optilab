"""Detect grid cells in the uploaded image and fit radial distortion.

This is a conservative fallback for grids affected by uneven lighting.  It
requires a well-populated two-dimensional grid and adequate image coverage.
"""
from __future__ import annotations
import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from . import distortion_cal as dc


def _merge(values, threshold):
    groups = []
    for value in sorted(values):
        if not groups or value - np.mean(groups[-1]) > threshold:
            groups.append([value])
        else:
            groups[-1].append(value)
    return np.asarray([np.mean(g) for g in groups])


def measure_cells(image):
    height, width = image.shape[:2]
    if min(height, width) < 100:
        return None
    factor = min(1.0, 896 / max(height, width))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
    gray = cv2.resize(gray, (round(width*factor), round(height*factor)), interpolation=cv2.INTER_AREA)
    hh, ww = gray.shape
    background = cv2.GaussianBlur(gray, (0, 0), max(4, min(hh, ww)*0.025))
    normalized = cv2.divide(gray, background, scale=200)
    dark = (normalized < 160).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(1-dark)
    minimum, maximum = min(hh, ww)*0.02, min(hh, ww)*0.16
    records = [(cx,cy,cw,ch) for (x,y,cw,ch,area),(cx,cy) in zip(stats[1:],centers[1:])
               if minimum < cw < maximum and minimum < ch < maximum
               and .5 < cw/ch < 2 and area > .5*cw*ch]
    if len(records) < 30:
        return None
    points = np.asarray(records)
    mw, mh = np.median(points[:,2:4], axis=0)
    # Remove components whose size is inconsistent with the majority of cells.
    points = points[(points[:,2] > mw*.55) & (points[:,2] < mw*1.6)
                    & (points[:,3] > mh*.55) & (points[:,3] < mh*1.6)]
    if len(points) < 30:
        return None
    mw,mh = np.median(points[:,2:4],axis=0)
    refy = _merge(points[abs(points[:,0]-np.median(points[:,0]))<mw*.8,1],mh*.5)
    refx = _merge(points[abs(points[:,1]-np.median(points[:,1]))<mh*.8,0],mw*.5)
    if min(len(refx),len(refy)) < 5:
        return None
    assigned = {}
    for px,py,_,_ in points:
        i,j = int(np.argmin(abs(refy-py))),int(np.argmin(abs(refx-px)))
        if abs(refy[i]-py)>mh*.55 or abs(refx[j]-px)>mw*.55:
            continue
        distance = abs(refy[i]-py)+abs(refx[j]-px)
        if (i,j) not in assigned or distance < assigned[i,j][0]:
            assigned[i,j] = (distance,px/factor-width/2,py/factor-height/2)
    rows = [[p[1:] for (i,j),p in assigned.items() if i==n] for n in range(len(refy))]
    cols = [[p[1:] for (i,j),p in assigned.items() if j==n] for n in range(len(refx))]
    groups = []
    tolerance = max(3.0, min(mw,mh)/factor*.15)
    for row in rows+cols:
        if len(row)<5:
            continue
        a = np.asarray(row)
        vx,vy,x0,y0 = cv2.fitLine(a.astype('float32'),cv2.DIST_HUBER,0,.01,.01).flatten()
        residual = abs((a[:,0]-x0)*vy-(a[:,1]-y0)*vx)
        clean = a[residual < tolerance]
        if len(clean)>=5:
            groups.append(clean)
    if len(groups)<10 or len(assigned)<30:
        return None
    coords = np.asarray([v[1:] for v in assigned.values()])
    span_x = float(np.ptp(coords[:,0])/width)
    span_y = float(np.ptp(coords[:,1])/height)
    if min(span_x,span_y)<.50 or span_x*span_y<.35:
        return None
    objective = lambda k: sum(dc._e_cal(k,a[:,0],a[:,1],width,height) for a in groups)
    fitted = minimize_scalar(objective,bounds=(-1,1),method='bounded',options={'xatol':1e-9})
    k1 = float(fitted.x)
    tv = dc._compute_tv_distortion(k1)
    npts = sum(len(a) for a in groups)
    rms = float(np.sqrt(fitted.fun/npts))
    # Prevent mismatched cells, flat objectives or invalid radial models from
    # becoming plausible-looking numbers.
    if not fitted.success or tv is None or abs(k1)>=.999 or rms > tolerance*.5:
        return None
    if max(objective(k1-.01),objective(k1+.01))-fitted.fun < 1e-8:
        return None
    metrics = {'k1':k1,'smia_tv_pct':tv*100,'tv_distortion':tv,
               'distortion_type':'pincushion' if tv>1e-6 else ('barrel' if tv < -1e-6 else 'none'),
               'reprojection_rms':rms,'n_vertical_lines':len(cols),'n_horizontal_lines':len(rows),
               'n_points':npts,'grid_coverage_fraction':round(span_x*span_y,3),'grid_method':'cell_centers'}
    return {'success':True,'message':f'网格单元拟合完成：k1={k1:.6f}，TV={tv*100:.3f}%；请检查网格覆盖范围和拟合图',
            'metrics':metrics,'intermediate':{'cell_groups':groups,'width':width,'height':height,'k1':k1,
                            'preview':cv2.resize(image,(ww,hh),interpolation=cv2.INTER_AREA)}}


def visualize_cells(result, output_dir):
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(output_dir,exist_ok=True)
    inter=result['intermediate']; w,h,k=inter['width'],inter['height'],inter['k1']
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    axes[0].imshow(inter['preview'], extent=(-w/2,w/2,h/2,-h/2), alpha=.72)
    for group in inter['cell_groups']:
        x,y=group[:,0],group[:,1]
        axes[0].plot(x,y,'.',markersize=2)
        s=1+4*k*(x*x+y*y)/(w*w+h*h)
        axes[1].plot(x*s,y*s,'.',markersize=2)
    for ax,title in zip(axes,['Detected cell centers','Corrected cell centers']):
        ax.set_title(title);ax.set_aspect('equal');ax.set_ylim(h/2,-h/2);ax.grid(alpha=.2)
    fig.tight_layout(); path=os.path.join(output_dir,'grid_cell_fit.png');fig.savefig(path,dpi=130);plt.close(fig)
    return {'grid_cell_fit':path}
