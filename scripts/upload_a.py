# Upload a model set to threepipe cloud a/ (immutable, 1-year cache): every graph and weight shard as
# a/<sha8>/marigold-<set>-<key>-<file>, then write the set index (models.json) that maps them.
# usage: upload_a.py <setdir> <setname> <index_out.json> [key ...]   (setdir/<key>/<name>.json from fp16.py)
import sys, os, json, hashlib, time, urllib.request, concurrent.futures as cf
env = dict(l.strip().split('=', 1) for l in open(os.path.expanduser('~/.config/threepipe-cloud/.env')) if '=' in l)
KEY = env['TP_CLOUD_KEY']
setdir, setname, index_out = sys.argv[1:4]
keys = sys.argv[4:] or sorted(d for d in os.listdir(setdir) if os.path.isdir(os.path.join(setdir, d)))
index = json.load(open(index_out)) if os.path.exists(index_out) else {}
index.setdefault('models', {})
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def put(local, name):
    s = sha(local)
    for k in range(5):
        try:
            with open(local, 'rb') as f:
                req = urllib.request.Request(f'https://cloud.threepipe.org/api/v1/uploads/a/{name}', data=f.read(), method='PUT',
                                             headers={'Authorization': 'Bearer ' + KEY, 'content-type': 'application/octet-stream', 'x-content-sha256': s, 'user-agent': 'curl/8.5.0'})
            r = json.loads(urllib.request.urlopen(req, timeout=900).read())
            assert r['sha256'] == s, r
            return {'url': r['url'], 'size': os.path.getsize(local), 'sha256': s, 'existed': bool(r.get('existed'))}
        except Exception as e:
            last = f'{e} {getattr(e, "read", lambda: b"")()[:300]}'; time.sleep(3 * 2 ** k)
    raise RuntimeError(f'{name}: {last}')
for key in keys:
    d = os.path.join(setdir, key)
    man = json.load(open(os.path.join(d, next(f for f in os.listdir(d) if f.endswith('.json')))))
    files = [man['model']] + man['externalData']
    t0 = time.time()
    with cf.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda f: put(os.path.join(d, f), f'marigold-{setname}-{key}-{f}'), files))
    g, data = res[0], res[1:]
    index['models'][key] = {'graph': g['url'], 'graphSha256': g['sha256'],
                            'externalData': [{'path': f, 'url': r['url'], 'size': r['size'], 'sha256': r['sha256']} for f, r in zip(man['externalData'], data)]}
    print(key, len(files), 'files', sum(r['size'] for r in res), 'bytes', f'{time.time() - t0:.0f}s', 'existed', sum(r['existed'] for r in res), flush=True)
    json.dump(index, open(index_out, 'w'), indent=1)
