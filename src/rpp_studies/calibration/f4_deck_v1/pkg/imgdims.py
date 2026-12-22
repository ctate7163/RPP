import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import eodcfg as _EC
import re, sys
t = open(sys.argv[1], 'rb').read(120000).decode('latin1').replace('\r', '')
m = re.search(r'\nOBJECT\s*=\s*IMAGE\n(.*?)\nEND_OBJECT', t, re.S)
g = lambda k: re.search(r'\n\s*' + k + r'\s*=\s*(\d+)', m.group(1)).group(1)
print(f"{g('LINES')}x{g('LINE_SAMPLES')}")
