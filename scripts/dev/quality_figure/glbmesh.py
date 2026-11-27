import json, struct, numpy as np
def load(path):
    b=open(path,'rb').read(); n=struct.unpack_from('<I',b,12)[0]; doc=json.loads(b[20:20+n]); b0=20+n+8
    def acc(i,dt,k):
        a=doc['accessors'][i]; v=doc['bufferViews'][a['bufferView']]; o=b0+(v.get('byteOffset') or 0)+(a.get('byteOffset') or 0)
        return np.frombuffer(b,dt,a['count']*k,o).reshape(a['count'],k) if k>1 else np.frombuffer(b,dt,a['count'],o)
    out={}
    for me in doc['meshes']:
        for p in me['primitives']:
            V=acc(p['attributes']['POSITION'],np.float32,3).copy(); a=doc['accessors'][p['indices']]
            dt={5125:np.uint32,5123:np.uint16}[a['componentType']]; F=acc(p['indices'],dt,1).reshape(-1,3).astype(np.int64)
            out.setdefault(me.get('name','?'),[]).append((V,F))
    return doc,out
