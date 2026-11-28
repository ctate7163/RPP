import json, struct, numpy as np
def load(path):
    """{'doc', 'bin', 'meshes': {name: [{'V','F','uv','image': index or None}]}, 'images': [bytes]}"""
    b = open(path, 'rb').read(); n = struct.unpack_from('<I', b, 12)[0]; doc = json.loads(b[20:20 + n]); b0 = 20 + n + 8
    def view(i):
        v = doc['bufferViews'][i]; o = b0 + (v.get('byteOffset') or 0); return b[o:o + v['byteLength']]
    def acc(i, dt, k):
        a = doc['accessors'][i]; v = doc['bufferViews'][a['bufferView']]; o = b0 + (v.get('byteOffset') or 0) + (a.get('byteOffset') or 0)
        x = np.frombuffer(b, dt, a['count'] * k, o); return x.reshape(a['count'], k) if k > 1 else x
    imgs = [view(im['bufferView']) for im in doc.get('images', [])]
    out = {}
    for me in doc['meshes']:
        for p in me['primitives']:
            V = acc(p['attributes']['POSITION'], np.float32, 3).copy()
            uv = acc(p['attributes']['TEXCOORD_0'], np.float32, 2).copy() if 'TEXCOORD_0' in p['attributes'] else None
            a = doc['accessors'][p['indices']]; dt = {5125: np.uint32, 5123: np.uint16}[a['componentType']]
            F = acc(p['indices'], dt, 1).reshape(-1, 3).astype(np.int64)
            img = None
            if 'material' in p:
                mt = doc['materials'][p['material']]; t = (mt.get('pbrMetallicRoughness') or {}).get('baseColorTexture')
                if t is not None: img = doc['textures'][t['index']]['source']
            out.setdefault(me.get('name', '?'), []).append({'V': V, 'F': F, 'uv': uv, 'image': img})
    return {'doc': doc, 'meshes': out, 'images': imgs}
