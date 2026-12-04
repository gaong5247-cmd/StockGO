"""Check named engine defaults and explicit override on actual binaries."""
import subprocess,sys
for exe,mode in zip(sys.argv[1:],('classic','tactical')):
    def run(args):
        r=subprocess.run([exe,*args],input='name\nstockgo_search_mode\nboardsize 9\ngenmove b\nquit\n',text=True,capture_output=True,check=True,timeout=15)
        parts=r.stdout.strip().split('\n\n')
        assert len(parts)==5 and all(s.startswith('=') for s in parts),r.stdout
        return parts
    a=run(['--time-ms','20'])
    assert a[0]=='= StockGO '+mode.title() and a[1]=='= '+mode,a
    other='classic' if mode=='tactical' else 'tactical'
    b=run(['--search',other,'--time-ms','20'])
    assert b[0]=='= StockGO '+other.title() and b[1]=='= '+other,b
print('Both executable defaults, GTP names, overrides and legal move tests passed.')
