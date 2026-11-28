# Cetak fold berikutnya yang belum tersimpan untuk backbone E58 (0 kalau belum ada file)
import numpy as np, os, sys
p = os.path.join(os.path.dirname(__file__), '..', 'models', f'e58_{sys.argv[1]}_testframe.npy')
PT = np.load(p) if os.path.exists(p) else np.zeros((5, 1, 1))
d = [f for f in range(5) if np.abs(PT[f]).sum() > 0]
print(max(d) + 1 if d else 0)
