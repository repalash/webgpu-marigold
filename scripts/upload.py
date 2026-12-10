# Upload files to threepipe cloud p/<page>/..., skipping ones already served with the same size (FORCE=1: upload all).
# Key: TP_CLOUD_KEY in ~/.config/threepipe-cloud/.env. usage: upload.py <prefix> <local>::<remote path under prefix> ...
import sys, os, json, time, urllib.request, concurrent.futures as cf
env = dict(l.strip().split('=', 1) for l in open(os.path.expanduser('~/.config/threepipe-cloud/.env')) if '=' in l)
KEY = env['TP_CLOUD_KEY']
prefix, pairs = sys.argv[1], [a.split('::') for a in sys.argv[2:]]  # local::remote_rel
def served_size(rel):
    try:
        r = urllib.request.urlopen(urllib.request.Request(f'https://files.threepipe.org/{prefix}/{rel}', method='HEAD', headers={'user-agent': 'curl/8.5.0'}), timeout=30)
        return int(r.headers.get('content-length') or -1)
    except Exception: return -1
def put(local, rel):
    size = os.path.getsize(local)
    if not os.environ.get('FORCE') and served_size(rel) == size: return rel, 'skip'
    for k in range(5):
        try:
            with open(local, 'rb') as f:
                req = urllib.request.Request(f'https://cloud.threepipe.org/api/v1/uploads/{prefix}/{rel}', data=f.read(), method='PUT', headers={'Authorization': 'Bearer ' + KEY, 'content-type': 'application/octet-stream', 'user-agent': 'curl/8.5.0'})
            r = urllib.request.urlopen(req, timeout=600); json.loads(r.read()); return rel, 'ok'
        except Exception as e:
            err = getattr(e, 'read', lambda: b'')()[:200]; time.sleep(3 * 2 ** k); last = f'{e} {err}'
    return rel, 'FAIL ' + last
t0 = time.time(); done = 0
with cf.ThreadPoolExecutor(4) as ex:
    for rel, st in ex.map(lambda p: put(*p), pairs):
        done += 1; print(f'[{done}/{len(pairs)} {time.time()-t0:.0f}s] {st} {rel}', flush=True)
