import numpy as np,pandas as pd,cv2 as c,sys,os
from scipy.io import loadmat
from reference import *
folder=sys.argv[1] if len(sys.argv)>1 else 'ref'
s=pd.read_csv(folder+'/scores.csv');D=s.pivot(index='ID',columns='Method',values='Dice')
summ=s.groupby('Method').mean(numeric_only=True);summ['AbsAreaError']=(s.Area-s.GT).abs().groupby(s.Method).mean()
print(summ.to_string());summ.to_csv(folder+'/summary.csv')
rows=[]
for a,b in [(2,1),(3,2),(4,3),(4,2)]:
 d=(D[a]-D[b]).values;lo,hi=np.percentile(np.random.default_rng(2026).choice(d,(10000,75)).mean(1),[2.5,97.5])
 rows.append([a,b,d.mean(),lo,hi,sum(d>0),sum(d<0),sum(d==0)])
z=pd.DataFrame(rows,columns='A B Diff Low High Win Loss Tie'.split());print(z);z.to_csv(folder+'/paired.csv',index=False)
print((D[4]-D[3]).nlargest(2));print((D[3]-D[2]).nsmallest(2))
tt=pd.read_csv('split.csv');print(tt.groupby('Set').size())
def infer(x,w):
 x=t.tensor(x.copy()).permute(2,0,1)[None].float()/255;stack=[]
 for i in range(1,9):
  if 5<=i<=7:x=t.cat([F.interpolate(x,scale_factor=2),stack.pop()],1)
  x=F.conv2d(x,t.tensor(w['W'+str(i)]).permute(3,2,0,1),t.tensor(w['B'+str(i)]).flatten(),padding=int(i<8))
  if i<8:x=x.relu()
  if i<4:stack.append(x);x=F.max_pool2d(x,2)
 return x.sigmoid()[0,0].numpy()
W=[loadmat(folder+'/M%d.mat'%i) for i in (2,3)]
f=[];err=0
for id in D.index:
 x=c.imread('data/'+id+'.png')[:,:,::-1];g=c.imread('data/'+id+'_segmentation.png',0)>0
 m=np.stack(np.hsplit(c.imread(folder+'/'+id+'.png',0)>0,4))
 for i in range(4):assert abs(metrics(m[i],g)[0]-D.loc[id,i+1])<1e-10
 for i,v in enumerate((x,prep(x))):err+=np.count_nonzero((infer(v,W[i])>.5)!=m[1+i])
 a=m[3];cnt=c.findContours(a.astype(np.uint8),c.RETR_EXTERNAL,c.CHAIN_APPROX_NONE)[0]
 l=sum(c.arcLength(q,True) for q in cnt)
 f.append([id,a.sum(),100*a.mean(),l,4*np.pi*a.sum()/l**2 if l else np.nan,*(x[a].mean(0) if a.any() else [np.nan]*3)])
print('pixel mismatches',err)
pd.DataFrame(f,columns='ID Area Percent Perimeter Circularity R G B'.split()).to_csv(folder+'/features.csv',index=False)
