# Upload loose files to threepipe cloud a/<sha8>/<prefix><name>; prints a JSON map name -> url.
import sys, os, json, hashlib, urllib.request
env = dict(l.strip().split('=', 1) for l in open(os.path.expanduser('~/.config/threepipe-cloud/.env')) if '=' in l)
prefix, files = sys.argv[1], sys.argv[2:]
out = {}
for p in files:
    b = open(p, 'rb').read(); s = hashlib.sha256(b).hexdigest(); name = prefix + os.path.basename(p)
    req = urllib.request.Request(f'https://cloud.threepipe.org/api/v1/uploads/a/{name}', data=b, method='PUT', headers={'Authorization': 'Bearer ' + env['TP_CLOUD_KEY'], 'content-type': 'application/octet-stream', 'x-content-sha256': s, 'user-agent': 'curl/8.5.0'})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read()); out[os.path.basename(p)] = r['url']
print(json.dumps(out, indent=1))
