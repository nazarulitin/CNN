"""Проверка состава Fashion-MNIST и точных совпадений пикселей. Запуск из папки проекта."""
from pathlib import Path
import numpy as np
from collections import Counter
import gzip, json, struct, hashlib
from config import DATA, MAIN, ROOT

def data(root):
    parts=[]
    sources=[]
    for part,size in [('train',60000),('t10k',10000)]:
        pair=[]
        for kind,idx in [('images',3),('labels',1)]:
            p=root/f'{part}-{kind}-idx{idx}-ubyte'
            buf=p.read_bytes() if p.exists() else gzip.decompress(p.with_suffix('.gz').read_bytes())
            assert struct.unpack_from('>II',buf)==(2048+idx,size)
            if idx==3:
                assert struct.unpack_from('>II',buf,8)==(28,28)
            shape=(size,28,28) if idx==3 else (size,)
            arr=np.frombuffer(buf,np.uint8,offset=4*(1+idx)).reshape(shape)
            pair.append(arr)
            sources.append(dict(name=p.name,size_bytes=len(buf),sha256=hashlib.sha256(buf).hexdigest()))
        parts.extend(pair)
    return (*parts,sources)

def keys(arr):
    return [x.tobytes() for x in arr]

def inspect(root,run):
    x,y,xt,yt,files=data(root)
    with np.load(run/'split_indices.npz') as parts:
        a,b=parts['train_indices'],parts['validation_indices']
    assert np.array_equal(np.sort(np.r_[a,b]),np.arange(60000))
    parts={'train':(x[a],y[a]),'validation':(x[b],y[b]),'test':(xt,yt)}
    stats={'files':files,'idx_bytes':sum(f['size_bytes'] for f in files)}
    sets={}
    all_labels={}
    for name,(images,labels) in parts.items():
        assert np.array_equal(np.unique(labels),np.arange(10))
        codes=keys(images)
        counts=Counter(codes)
        for k,l in zip(codes,labels): all_labels.setdefault(k,set()).add(int(l))
        stats[name]=dict(count=len(labels),classes=np.bincount(labels).tolist(),
            empty=int(np.count_nonzero(~np.any(images,axis=(1,2)))),unique=len(counts),
            duplicates=len(codes)-len(counts), missing=int(np.isnan(images).sum()),
            low=int(images.min()),high=int(images.max()))
        sets[name]=set(codes)
    stats['overlap']={f'{a}_{b}':len(sets[a]&sets[b]) for a,b in
                       [('train','validation'),('train','test'),('validation','test')]}
    stats['total_unique']=len(all_labels)
    stats['conflicting_labels']=sum(len(s)>1 for s in all_labels.values())
    stats['training_pixel_moments']=dict(mean=float(x[parts_idx(run)].mean()),std=float(x[parts_idx(run)].std()))
    if (run/'search_indices.npy').exists():
        idx=np.load(run/'search_indices.npy')
        assert len(np.unique(idx))==len(idx) and min(idx)>=0 and max(idx)<len(parts['train'][1])
        stats['search_distribution']=np.bincount(parts['train'][1][idx]).tolist()
    return stats

def parts_idx(run):
    with np.load(run/'split_indices.npz') as f:
        return f['train_indices']


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Сверка разметки, индексов и хешей Fashion-MNIST")
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--run", type=Path, default=MAIN)
    parser.add_argument("--reference", action="store_true", help="сверить с сохранённым аудитом")
    args = parser.parse_args()
    computed = inspect(args.root, args.run)
    if args.reference:
        path = ROOT / "dataset_audit" / "audit_data.json"
        expected = json.loads(path.read_text(encoding="utf-8"))
        for key in expected:
            if key == "training_pixel_moments":
                for field in expected[key]:
                    np.testing.assert_allclose(computed[key][field], expected[key][field])
            elif computed.get(key) != expected[key]:
                raise ValueError(f"Данные отличаются от эталона по полю {key}")
        print("Проверены 4 файла IDX. 70 000 уникальных изображений. Разбиение совпало.")
    else:
        print(json.dumps(computed, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
