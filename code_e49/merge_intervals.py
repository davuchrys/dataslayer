"""Ubah cheat_intervals.json (alat anotasi teman) -> format ringkas untuk exp33_arch.py (IVFILE).
Pakai: python code_e49/merge_intervals.py <cheat_intervals.json> <out.txt>
Cek: 160 entri lama tidak berubah, n_frames cocok videos.csv (toleransi 3), interval valid & tidak tumpang tindih.
Angka interval disalin apa adanya (sama dengan versi 1 yang dipakai E48–E50)."""
import sys, json, pandas as pd
j = json.load(open(sys.argv[1], encoding='utf-8'))
vd = pd.read_csv(r'E:\Dataslayer2.0\processed\videos.csv').set_index('video_id')
old = {}
for l in open(r'E:\Dataslayer2.0\anotasi_teman\cheat_intervals_compact.txt', encoding='utf-8'):
    if l.startswith('#') or not l.strip(): continue
    v, f, n, s = l.split(); old[v] = [tuple(map(int, a.split('-'))) for a in s.split(';')]
bad, lines = [], []
for k in sorted(j):
    e = j[k]; iv = [tuple(map(int, a)) for a in e['intervals']]; vid = 's' + k
    if vid not in vd.index: bad.append(f'{k}: tidak ada di videos.csv'); continue
    if vd.label[vid] != 1: bad.append(f'{k}: bukan video cheat')
    if abs(vd.n_frame[vid] - e['n_frames']) > 3: bad.append(f"{k}: n_frames {e['n_frames']} vs {vd.n_frame[vid]}")
    if not iv: bad.append(f'{k}: belum ada interval'); continue
    for (a0, a1), nx in zip(iv, iv[1:] + [None]):
        if not (0 <= a0 < a1 <= e['n_frames']): bad.append(f'{k}: interval {a0}-{a1} tidak valid')
        if nx and nx[0] < a1: bad.append(f'{k}: tumpang tindih {a0}-{a1} & {nx}')
    if k in old and old[k] != iv: print('BERUBAH dari versi 1:', k, old[k], '->', iv)
    lines.append(f"{k} {e['fps']} {e['n_frames']} " + ';'.join(f'{a}-{b}' for a, b in iv))
subs = sorted({k[:2] for k in j}); new = sorted(set(j) - set(old))
print('entri', len(j), '| baru', len(new), '| subjek', subs)
missing = [v[1:] for v in vd.index[(vd.label == 1)] if v[1:] not in j]
print('video cheat yang belum dianotasi:', len(missing), missing[:10])
print('MASALAH:' if bad else 'tidak ada masalah', *bad, sep='\n  ')
if len(sys.argv) > 2:
    open(sys.argv[2], 'w', encoding='utf-8').write(f'# Dari {sys.argv[1]}. Format: video fps n_frames start-end[;start-end...] (frame)\n' + '\n'.join(lines) + '\n')
    print('ditulis', sys.argv[2], len(lines), 'baris')
