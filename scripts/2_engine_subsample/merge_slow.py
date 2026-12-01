"""Merge depth-18 MultiPV-20 re-searches of slow positions into the subset files; exclude unfinished ones.
Conventions in subset records: eval_before/eval_after White POV (pawns, clamped +-10); topk mover POV, descending.
For each re-searched position at ply p: replace topk, eval_before, best_move, best_match, top3_match, gap12 at p,
and eval_after/cpl/is_blunder at p-1 (its value comes from position p). Unfinished positions: drop p and p-1."""
import json, glob, os, sys, collections
# usage: python merge_slow.py <raw_dir>   (folder containing run2026_v2/, run2026_ext/ and the slow_done*.jsonl re-search files)
U=sys.argv[1] if len(sys.argv)>1 else '.'
os.makedirs('mpv_merged', exist_ok=True)
slow={}
for f in ['slow_done.jsonl','slow_done_mac.jsonl','slow_done_mac2.jsonl']:
    for l in open(f'{U}/{f}'):
        r=json.loads(l); k=(r['cell'],r['game_id'],r['ply'])
        if k not in slow: slow[k]=r
assert all(r['depth']==18 for r in slow.values())
log=collections.Counter(); excl={}
for f in sorted(glob.glob(f'{U}/run2026_*/rescore/depth18_mpv20_subset/*.jsonl')):
    cell=os.path.basename(f)[:-6]
    R=[json.loads(l) for l in open(f)]
    idx={(r['game_id'],r['ply']):i for i,r in enumerate(R)}
    drop=set()
    for i,r in enumerate(R):
        if r.get('sf_restart',0)<3: continue
        k=(cell,r['game_id'],r['ply'])
        if k not in slow:
            drop.add((r['game_id'],r['ply'])); drop.add((r['game_id'],r['ply']-1)); log['unfinished']+=1; continue
        s=slow[k]; sign=1 if r['ply']%2==0 else -1
        top=sorted([v*sign for _,v in s['lines']],reverse=True)
        r['topk']=top; r['eval_before']=s['lines'][0][1]; r['best_move']=s['lines'][0][0]
        r['best_match']=int(r['played']==r['best_move']); r['top3_match']=int(r['played'] in [u for u,_ in s['lines'][:3]])
        r['gap12']=round(top[0]-top[1],2) if len(top)>1 else 0.0; r['sf_restart']=18; log['merged']+=1
        j=idx.get((r['game_id'],r['ply']-1))
        if j is not None:
            p=R[j]; p['eval_after']=r['eval_before']; sg=1 if p['ply']%2==0 else -1
            p['cpl']=round(max(0.0,(p['eval_before']-p['eval_after'])*sg),2); p['is_blunder']=int(p['cpl']>2.0); log['prev_updated']+=1
    keep=[r for r in R if (r['game_id'],r['ply']) not in drop]
    excl[cell]=len(R)-len(keep); log['rows_dropped']+=len(R)-len(keep); log['rows_total']+=len(R)
    with open(f'mpv_merged/{cell}.jsonl','w') as fh:
        for r in keep: fh.write(json.dumps(r)+'\n')
print(dict(log)); print(excl)
json.dump({'log':dict(log),'excluded_rows_per_cell':excl},open('merge_log.json','w'),indent=1)
