"""Rebuild phase labels from validated human start-only annotations; no image reads.
Run with --apply after inspecting the dry-run report. Visible labels remain v3.
"""
import argparse,json,math,os,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT,add_label_columns
ROOT=Path(ROOT)
def phase_clip(start):return max(0,math.ceil(start-.5-1e-9))
def build(old,human):
 expected=set(map(tuple,old.loc[old.behaviour!='Writing_Answers',['subject','behaviour']].drop_duplicates().to_numpy()))
 assert not human.duplicated(['subject','behaviour']).any(),'duplicate annotations'
 assert set(map(tuple,human[['subject','behaviour']].to_numpy()))==expected,'incomplete/unexpected annotation pairs'
 assert (human.unsure==0).all(),'review unsure annotations first'
 assert human.bursts.astype('string').fillna('').eq('').all(),'this short-version builder accepts start-only annotations'
 lookup=human.set_index(['subject','behaviour']);out=old.copy();out['phase_start']=8;out['human_start_s']=np.nan;out['label_source']='auto_v3';boundary=old.boundary.to_numpy().copy()
 for name,g in old.groupby('name',sort=False):
  r=g.iloc[0]
  if r.behaviour=='Writing_Answers':continue
  a=lookup.loc[(r.subject,r.behaviour)]
  assert a.visible in ('both','front','side') and abs(a.lag_frames)<=180
  start=float(a.start_s)+(float(a.lag_frames)/30 if r.angle=='side' else 0)
  assert np.isfinite(start) and 0<=start<len(g),(name,start,len(g))
  idx=g.index;out.loc[idx,'phase_start']=phase_clip(start);out.loc[idx,'human_start_s']=start;out.loc[idx,'label_source']='human_start'
  after=np.clip(g['clip'].to_numpy()+1-start,0,1)
  boundary[idx]=((after>=.2-1e-9)&(after<=.8+1e-9)).astype(int)
 out=add_label_columns(out)
 # common's default start-1 boundary is inappropriate for fractional human onsets.
 out['boundary']=boundary
 assert out[['name','clip']].equals(old[['name','clip']])
 for col in ('state','cheat','cheat_vis','vis_boundary','coverage'):assert out[col].equals(old[col])
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--apply',action='store_true');args=ap.parse_args()
 f=ROOT/'features';src=f/'train_clips.csv';backup=f/'train_clips_auto.csv'
 old=pd.read_csv(backup if backup.exists() else src);human=pd.read_csv(f/'human_intervals.csv');out=build(old,human)
 report={'pairs':len(human),'unsure':int(human.unsure.sum()),'clips':len(out),'phase_class_changed':int((out.phase!=old.phase).sum()),'binary_phase_changed':int((out.cheat_phase!=old.cheat_phase).sum()),'boundary_changed':int((out.boundary!=old.boundary).sum()),'visible_changed':int((out.cheat_vis!=old.cheat_vis).sum()),'front_start_distribution':human.start_s.describe().to_dict(),'phase_positive_before':float(old.cheat_phase.mean()),'phase_positive_after':float(out.cheat_phase.mean())}
 table=out.assign(changed=(out.cheat_phase!=old.cheat_phase).astype(int),phase_changed=(out.phase!=old.phase).astype(int)).groupby('behaviour').agg(clips=('clip','size'),binary_changed=('changed','sum'),class_changed=('phase_changed','sum'),mean_start_s=('human_start_s','mean'))
 print(json.dumps(report,indent=2));print(table.to_string())
 logs=ROOT/'logs/plan4';logs.mkdir(exist_ok=True,parents=True)
 (logs/'label_report.json').write_text(json.dumps(report,indent=2)+'\n');table.to_csv(logs/'label_changes.csv')
 if not args.apply:return
 for filename in ('train_clips','train_intervals'):
  dst=f/(filename+'_auto.csv')
  if not dst.exists():shutil.copy2(f/(filename+'.csv'),dst)
 # Keep original visible intervals; add human phase provenance rather than pretending
 # a start annotation is a human-verified visible burst.
 intervals=pd.read_csv(f/'train_intervals_auto.csv')
 starts=out.groupby('name')[['human_start_s','phase_start']].first()
 intervals=intervals.drop(columns=['human_start_s','phase_start'],errors='ignore').join(starts,on='name')
 for data,path in ((intervals,f/'train_intervals.csv'),(out,src)):
  temp=path.with_suffix('.tmp');data.to_csv(temp,index=False);os.replace(temp,path)
 with (ROOT/'RESULTS.md').open('a') as stream:
  stream.write('\n## Human start labels (Plan 4, 17 Nov 2026)\n\n')
  stream.write('All 182 pairs annotated, zero unsure flags. Phase labels rebuilt from human onsets (side onset = front onset + lag_frames/30). First positive clip has at least 50% of its duration after onset; clips with 20–80% after onset are excluded from phase training. Visible v3 labels and coverage remain unchanged: start-only annotation does not verify visible bursts. Original label/interval CSVs backed up as *_auto.csv. Command: `python src/labels_from_human.py --apply`.\n\n```text\n'+json.dumps(report,indent=2)+'\n'+table.to_string()+'\n```\n')
 print('APPLIED with backups')
if __name__=='__main__':main()
