"""Inspect bounded PICO2 files without loading executable objects."""
import argparse,struct,zlib,math
from pathlib import Path

def inspect(data):
    if not 14<=len(data)<=150000:raise ValueError('invalid file length')
    magic,ver,arch,d,a,h=struct.unpack_from('<4sBBBBH',data)
    if (magic,ver,d,a)!=(b'SNP2',1,55,4) or arch not in (1,2):raise ValueError('unsupported header')
    if not 1<=h<=(128 if arch==1 else 256):raise ValueError('invalid hidden width')
    if zlib.crc32(data[:-4])!=struct.unpack_from('<I',data,len(data)-4)[0]:raise ValueError('CRC mismatch')
    shapes=[(h,55+h),(4,h)] if arch==1 else [(3*h,55),(3*h,h),(4,h)]
    cursor=10
    for rows,cols in shapes:
        end=cursor+8*rows+(rows*cols+1)//2
        if end>len(data)-4:raise ValueError('truncated tensor')
        values=struct.unpack_from('<'+'f'*(2*rows),data,cursor)
        if any(not math.isfinite(v) or abs(v)>1000 for v in values) or min(values[:rows])<=0:raise ValueError('invalid tensor metadata')
        cursor=end
    if cursor!=len(data)-4:raise ValueError('trailing payload')
    return dict(architecture=('clipped RNN' if arch==1 else 'GRU'),hidden=h,observation=d,actions=a,precision='packed INT4',shapes=shapes,bytes=len(data))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    path=p.parse_args().model
    with path.open('rb') as stream:data=stream.read(150001)
    print(inspect(data))
if __name__=='__main__':main()
