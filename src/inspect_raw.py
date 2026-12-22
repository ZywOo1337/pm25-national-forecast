from pathlib import Path
import h5py
import pandas as pd

root = Path(__file__).resolve().parents[2]
with h5py.File(root / '数据资料/ERA5-origin_2015-2024_3.mat', 'r') as f:
    def inspect(name, d):
        if isinstance(d, h5py.Dataset) and (name.startswith('#') or name == 'Time1'):
            print('META', name, d.shape, d.dtype, dict(d.attrs))
            if d.attrs.get('MATLAB_class') == b'char' and not d.attrs.get('MATLAB_empty', 0):
                print('TEXT', ''.join(chr(int(x)) for x in d[...].ravel()))
            elif d.size < 100:
                if h5py.check_dtype(ref=d.dtype):
                    print('REFS', [f[x].name if x else None for x in d[...].ravel()])
                else:
                    print('VALUES', d[...])
    f.visititems(inspect)
    for name in ['Time1', '#refs#/c', '#refs#/j', '#refs#/l', '#refs#/d', '#refs#/h/tz', 'BLH', 'RH', 'SSR', 'TP']:
        d = f[name]
        print(name, d.shape, dict(d.attrs))
        if d.size < 30:
            print(d[...])
        elif name.startswith('#refs#'):
            print(d[0, :3], d[0, -3:])
print(pd.read_excel(root / '数据资料/空气质量站点数据/China_airlocation.xls').head().to_string())
