import io, os, re
from urllib.request import Request,urlopen
class RangeFile(io.RawIOBase):
    def __init__(self,url,block=1048576):
        super().__init__()
        self.url,self.block=url,block
        with urlopen(Request(url,method='HEAD'),timeout=20) as r:
            self.size=int(r.headers['Content-Length'])
        self.pos=0
        self.cache={}
        import requests
        self.http=requests.Session()
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        self.pos=({0:0,1:self.pos,2:self.size}[whence])+offset
        return self.pos
    def read(self,n=-1):
        end=self.size if n<0 else min(self.size,self.pos+n)
        out=bytearray()
        while self.pos<end:
            a=self.pos//self.block*self.block
            b=min(self.size,a+self.block)
            if a not in self.cache:
                with self.http.get(self.url,headers={'Range':f'bytes={a}-{b-1}'},timeout=30,stream=True) as r:
                    if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {a}-{b-1}/'):
                        raise IOError(f'Wrong range: {r.status_code}, {r.headers.get("Content-Range")}')
                    self.cache[a]=r.content
                    if len(self.cache[a])!=b-a: raise IOError('Short HTTP read')
            k=min(b,end)
            out.extend(self.cache[a][self.pos-a:k-a])
            self.pos=k
        return bytes(out)
    def readinto(self,b):
        data=self.read(len(b))
        b[:len(data)]=data
        return len(data)

BASE='https://allen-brain-observatory.s3.amazonaws.com/visual-coding-neuropixels/ecephys-cache/'
def open_session(sid):
    return RangeFile(BASE+f'session_{sid}/session_{sid}.nwb')

if __name__=='__main__':
    import h5py
    with open_session(766640955) as remote, h5py.File(remote,'r') as h:
        print(list(h))
        for k in ['intervals','processing','acquisition','units','general/extracellular_ephys/electrodes']:
            print(k,list(h[k]))
        for k in h['intervals']:
            if 'grating' in k: print(k,[(n,d.shape) for n,d in h['intervals'][k].items()])
        for k in h['processing']:
            print(k,list(h['processing'][k]))
            for name, value in h['processing'][k].items():
                if 'running' in k.lower() or 'running' in name.lower():
                    print(value.name, list(value))
