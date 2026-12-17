"""Extract the processed predictor rows for the common projection footprint."""
from pathlib import Path
import sys
import rasterio
import pandas as pd
import numpy as np
from rasterio.windows import Window
from rasterio.transform import rowcol

def build(reference,source,destination):
    with rasterio.open(reference) as f:
        rows,cols=np.nonzero(f.read_masks(1))
        x,y=rasterio.transform.xy(f.transform,rows,cols)
    assert len(rows)==416993
    table=dict(Longitude=x,Latitude=y)
    for i in range(1,20):
        name=f'bio{i}.tif'
        file=source/f'wc2.1_30s_bio_{i}.tif'
        with rasterio.open(file if file.exists() else source/name) as grid:
            assert grid.crs.to_epsg()==4326
            r,c=map(np.asarray,rowcol(grid.transform,x,y))
            window=Window(c.min(),r.min(),np.ptp(c)+1,np.ptp(r)+1)
            data=grid.read(1,window=window,masked=True)
            values=data[r-r.min(),c-c.min()].astype('float32').filled(np.nan)
            assert np.isfinite(values).all()
            table[name]=values
    pd.DataFrame(table).to_parquet(destination,index=False,compression='zstd')
if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    build(root/'Data_S1/maps/paired_suitability_WGS84.tif',Path(sys.argv[1]),Path(sys.argv[2]))
