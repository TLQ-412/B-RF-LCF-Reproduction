"""Reconstruct predictors from public coordinates and user-acquired WorldClim grids."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd,rasterio
from rasterio.windows import Window

ROOT=Path(__file__).resolve().parents[1]
BIO=[f'bio{i}.tif' for i in range(1,20)]
def extract(frame,bio_dir):
    result=frame.copy()
    if bio_dir.is_file() and bio_dir.suffix.lower()=='.csv':
        # Use only the identifiers and predictors. The reference score columns never enter a fit.
        table=pd.read_csv(bio_dir,usecols=['occurrenceID']+BIO,float_precision='round_trip')
        unique=table.drop_duplicates().set_index('occurrenceID')
        if not unique.index.is_unique:
            raise ValueError('Conflicting predictors for the same occurrenceID')
        values=unique.loc[frame.occurrenceID,BIO].to_numpy(np.float32)
        if not np.isfinite(values).all():
            raise ValueError('Missing climate features')
        result[BIO]=values
        return result
    for i,col in enumerate(BIO,1):
        candidates=[bio_dir/col,bio_dir/f'wc2.1_30s_bio_{i}.tif']
        path=next((p for p in candidates if p.exists()),None)
        if path is None:raise FileNotFoundError('Missing '+str(candidates))
        with rasterio.open(path) as src:
            if src.crs.to_epsg()!=4326:raise ValueError(f'{path}: expected WGS84 geographic grid')
            # Resolve boundaries on the original study grid. Inverse transforms on
            # the global grid can place points on an exact edge one row farther south.
            study = rasterio.Affine(0.00833333333333333, 0., -178.83333333333334,
                                    0., -0.00833333333333333, -29.225)
            global_grid = rasterio.Affine(1/120, 0., -180., 0., -1/120, 90.)
            if src.shape == (21600, 43200) and src.transform.almost_equals(global_grid, precision=1e-12):
                dr, dc = 14307, 140
            elif src.shape == (2808, 42948) and src.transform.almost_equals(study, precision=1e-12):
                dr, dc = 0, 0
            else:
                raise ValueError(f'{path}: expected the official 30s grid or the original study extent')
            rows,cols=rasterio.transform.rowcol(study,result.Longitude.to_numpy(),result.Latitude.to_numpy())
            rows=np.asarray(rows)+dr
            cols=np.asarray(cols)+dc
            if not ((rows>=0)&(rows<src.height)&(cols>=0)&(cols<src.width)).all():
                raise ValueError('Coordinates outside '+str(path))
            # Narrow longitude strips avoid reading the ocean across the date line.
            v=np.empty(len(rows),dtype=np.float32)
            for strip in np.unique(cols//1024):
                loc = (cols//1024 == strip)
                rr,cc = rows[loc],cols[loc]
                r0,c0 = int(rr.min()),int(cc.min())
                window = Window(c0,r0,int(cc.max())-c0+1,int(rr.max())-r0+1)
                values = src.read(1,window=window,masked=True)[rr-r0,cc-c0]
                v[loc]=values.astype(np.float32).filled(np.nan)
            if src.nodata is not None:v[np.isclose(v,src.nodata)]=np.nan
            v[~np.isfinite(v)]=np.nan;result[col]=v
        print('EXTRACT',col,len(result),flush=True)
    if not np.isfinite(result[BIO].to_numpy()).all():raise ValueError('Missing predictor values in the frozen coordinate cohort')
    return result

def main():
    from subprocess import run
    import sys
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bio-dir",required=True,type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run([sys.executable,"-B",str(ROOT/"code/climate.py"),"inputs","--work",str(args.output),
         "--bio-dir",str(args.bio_dir)],check=True)

if __name__=="__main__":
    main()
