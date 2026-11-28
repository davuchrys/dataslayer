"""Filter git (clean): buang output gambar dari notebook (frame dataset berisi wajah tidak boleh tersebar). File lokal tidak diubah."""
import sys, json
raw = sys.stdin.buffer.read()
try:
    nb = json.loads(raw.decode('utf-8'))
except Exception:
    sys.stdout.buffer.write(raw); sys.exit()
for c in (nb.get('cells') or []):
    for o in (c.get('outputs') or []):
        d = o.get('data')
        if d:
            for k in [k for k in d if k.startswith('image/')]: del d[k]
            if not d: d['text/plain'] = ['[gambar dihapus: frame dataset]']
sys.stdout.buffer.write((json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))
