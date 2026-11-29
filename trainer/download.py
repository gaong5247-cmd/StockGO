"""Stream official daily KataGo self-play archives, extracting only NPZ files."""
import argparse
import datetime
from pathlib import Path
import shutil
import tarfile
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--date', required=True, help='YYYY-MM-DD, from katagoarchive.org/kata1/trainingdata/')
    p.add_argument('--out', type=Path, default=Path('data'))
    p.add_argument('--max-files', type=int, default=0, help='0 = all NPZ members')
    a = p.parse_args()
    date = datetime.date.fromisoformat(a.date).isoformat()
    if a.max_files < 0:
        p.error('max-files must be nonnegative')
    url = f'https://katagoarchive.org/kata1/trainingdata/{date}npzs.tgz'
    dest = a.out / date
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    print(url, flush=True)
    req = urllib.request.Request(url, headers={'User-Agent': 'StockGO-selfplay-research/0.1'})
    with urllib.request.urlopen(req, timeout=120) as response:
        with tarfile.open(fileobj=response, mode='r|gz') as archive:
            for m in archive:
                if not m.isfile() or not m.name.lower().endswith('.npz'):
                    continue
                # Do not extract arbitrary archive paths or links.
                name = f'{count:06d}-{Path(m.name).name}'
                target = dest / name
                src = archive.extractfile(m)
                if src is None:
                    continue
                temp = target.with_suffix('.part')
                with src, temp.open('wb') as f:
                    shutil.copyfileobj(src, f)
                if temp.stat().st_size != m.size:
                    raise IOError(f'incomplete member {m.name}')
                temp.replace(target)
                count += 1
                print(f'{count}: {target} ({m.size:,} bytes)', flush=True)
                if a.max_files and count >= a.max_files:
                    break
    if count == 0:
        raise RuntimeError('Archive contained no NPZ members')
    print(f'Extracted {count} NPZ files to {dest}')


if __name__ == '__main__':
    main()
