"""Parser, sensor, deterministic split and streaming-filter regression checks."""
import ctypes as c
import hashlib
import json
import struct
import sys
import unittest
import zlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R),str(R/'tools'),str(R/'baselines/frozen/src')]
from inspect_pico2 import inspect
from pico2.corruption import Corruption
from pico2.gated import GatedMemory
from sonapse_pico.env import GridWorld
class Contract(unittest.TestCase):
    def test_format(self):
        for path in (R/'models').glob('*.pico2'):
            data=path.read_bytes()
            self.assertEqual(inspect(data)['bytes'],len(data))
            for index,value in [(4,32),(5,255),(6,0),(7,255),(8,255),(9,255)]:
                body=bytearray(data[:-4]);body[index]=value
                bad=body+struct.pack('<I',zlib.crc32(body))
                with self.assertRaises(ValueError):inspect(bad)
            for bad in (data[:-1],data+b'X',b'SNP2'):
                with self.assertRaises(ValueError):inspect(bad)
    def test_sensors(self):
        obs=np.zeros(55,np.float32);obs[::2]=1
        for kind in ('flip','dropout','false_wall','missing_wall','occlusion','delay','burst','failure','correlated'):
            a,b=[Corruption(kind,.2,42) for _ in range(2)]
            zero=Corruption(kind,0,9)
            for _ in range(20):
                x=a.apply(obs)
                np.testing.assert_array_equal(x,b.apply(obs))
                np.testing.assert_array_equal(x[50:],obs[50:])
                np.testing.assert_array_equal(zero.apply(obs),obs)
    def test_seed_and_filter(self):
        lib=c.CDLL(str(R/'runtime/c/pico2.dll'))
        lib.memory_observe.argtypes=[c.POINTER(c.c_float),c.c_int]
        for noise in (0,.05,.3):
            e,f=GridWorld(477,noise=noise),GridWorld(477,noise=noise)
            g=GatedMemory();lib.memory_reset()
            for t in range(60):
                obs=e.obs();np.testing.assert_array_equal(obs,f.obs())
                expected=g.observe(obs)
                actual=obs.copy()
                lib.memory_observe(actual.ctypes.data_as(c.POINTER(c.c_float)),1)
                np.testing.assert_array_equal(actual,expected)
                e.step(t%4);f.step(t%4)
            if noise==0:self.assertFalse(g.detected)
    def test_manifest(self):
        for name,h in json.loads((R/'evidence/SHA256.json').read_text()).items():
            self.assertEqual(hashlib.sha256((R/name).read_bytes()).hexdigest(),h,name)
if __name__=='__main__':unittest.main()
