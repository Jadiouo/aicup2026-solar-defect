"""HTTP range 讀遠端 zip：只列目錄、抽指定成員，不整包下載。"""
import io, requests, zipfile
class RangeFile(io.RawIOBase):
    def __init__(s, url):
        s.url=url; r=requests.head(url,allow_redirects=True,timeout=60); s.size=int(r.headers['Content-Length']); s.url=r.url if r.url else url; s.pos=0; s.ses=requests.Session(); s.nbytes=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s,o,w=0):
        s.pos={0:o,1:s.pos+o,2:s.size+o}[w]; return s.pos
    def readinto(s,b):
        n=len(b)
        if n==0 or s.pos>=s.size: return 0
        e=min(s.pos+n,s.size)-1
        for t in range(5):
            try:
                r=s.ses.get(s.url,headers={'Range':f'bytes={s.pos}-{e}'},timeout=120); r.raise_for_status(); break
            except Exception as ex:
                if t==4: raise
        d=r.content; b[:len(d)]=d; s.pos+=len(d); s.nbytes+=len(d); return len(d)
def open_zip(url):
    f=RangeFile(url); return f, zipfile.ZipFile(io.BufferedReader(f,buffer_size=1<<16))
