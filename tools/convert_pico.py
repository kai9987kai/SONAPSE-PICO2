"""Convert the pinned PICO1 GRU export losslessly for direct packed inference."""
import sys
import struct
import zlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'baselines/frozen/src/sonapse_pico'))
from runtime import load
def convert(source,dest):
    header, tensors=load(source)
    h=header['model']['hidden']
    if header['model']['kind']!='gru' or h>256 or header['model']['in_dim']!=55:
        raise ValueError('unsupported GRU')
    body=bytearray(struct.pack('<4sBBBBH',b'SNP2',1,2,55,4,h))
    for key,bias,shape in [('w_ih','b_ih',(3*h,55)),('w_hh','b_hh',(3*h,h)),('head_w','head_b',(4,h))]:
        entry=next(t for t in header['tensors'] if t['name']==key)
        if entry['dtype']!='i4' or tensors[key].shape!=shape:raise ValueError('requires packed INT4 GRU')
        data=source.read_bytes()
        hs=struct.unpack_from('<I',data,8)[0]
        offset=(12+hs+7)//8*8
        start=offset+entry['scale']['offset']
        body.extend(np.frombuffer(data,'<f2',shape[0],start).astype('<f4').tobytes())
        body.extend(tensors[bias].astype('<f4').tobytes())
        start=offset+entry['offset']
        body.extend(data[start:start+entry['nbytes']])
    dest.write_bytes(body+struct.pack('<I',zlib.crc32(body)))
if __name__=='__main__':
    convert(Path(sys.argv[1]),Path(sys.argv[2]))
