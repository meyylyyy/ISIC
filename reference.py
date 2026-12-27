"""Independent CPU benchmark. Run from project root. Writes fresh runs in rerun/."""
import torch as t, torch.nn as nn, torch.nn.functional as F, cv2 as c,numpy as np,time,csv,os,copy
from scipy.io import savemat
t.set_num_threads(4);c.setNumThreads(1)
def prep(x):
 b=c.medianBlur(x,3).astype(float)
 y=np.floor(b.mean(2)+.5).astype(int)
 lut=np.zeros((4,4,256))
 for i in range(4):
  for j in range(4):
   h=np.minimum(12,np.bincount(y[i*32:i*32+32,j*32:j*32+32].ravel(),minlength=256))
   lut[i,j]=255*np.cumsum(h+(1024-h.sum())/256)/1024
 r=np.clip((np.arange(128)+.5)/32-.5,0,3);a=r.astype(int);b1=np.minimum(a+1,3);v=r-a
 u=sum(w[:,None]*q[None,:]*lut[i[:,None],j[None,:],y] for i,w in [(a,1-v),(b1,v)] for j,q in [(a,1-v),(b1,v)])
 return np.clip(np.floor(b+.5*(u-y)[:,:,None]+.5),0,255).astype('uint8')
def otsu(x):
 y=c.cvtColor(c.medianBlur(x,3),c.COLOR_RGB2GRAY)
 return post(c.threshold(y,0,255,c.THRESH_BINARY_INV+c.THRESH_OTSU)[1]>0)
def post(x):
 k=np.array([[0,1,0],[1,1,1],[0,1,0]],np.uint8)
 m=c.morphologyEx(c.morphologyEx(x.astype('uint8'),c.MORPH_OPEN,k),c.MORPH_CLOSE,k)
 n,l,s,_=c.connectedComponentsWithStats(m)
 if n<2:return m>0
 m=np.pad((l==s[1:,4].argmax()+1).astype('uint8'),1)
 c.floodFill(m,None,(0,0),2)
 return m[1:-1,1:-1]!=2
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.blocks=nn.ModuleList(nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU()) for i,o in [(3,16),(16,32),(32,64),(64,128),(192,64),(96,32),(48,16)])
  self.out=nn.Conv2d(16,1,1)
 def forward(self,x):
  s=[]
  for b in self.blocks[:3]:
   x=b(x);s.append(x);x=F.max_pool2d(x,2)
  x=self.blocks[3](x)
  for b in self.blocks[4:]:x=b(t.cat([F.interpolate(x,scale_factor=2),s.pop()],1))
  return self.out(x)[:,0]
def export(net,path):
 d={}
 for i,layer in enumerate([nn.utils.fusion.fuse_conv_bn_eval(b[0],b[1]) for b in net.blocks]+[net.out],1):
  d['W'+str(i)]=layer.weight.detach().numpy().transpose(2,3,1,0)
  d['B'+str(i)]=layer.bias.detach().numpy()
 savemat(path,d)
def metrics(p,g):
 a=int((p&g).sum());b=int(p.sum());d=int(g.sum())
 return [2*a/(b+d),a/(b+d-a),a/max(b,1),a/d,b,d]
def train(x,y,idx,folder,epochs):
 t.manual_seed(2026)
 net=Net().to(memory_format=t.channels_last);opt=t.optim.Adam(net.parameters(),lr=.001)
 x=t.tensor(x,dtype=t.float32).permute(0,3,1,2)/255
 y=t.tensor(y,dtype=t.float32)
 best=-1;log=[]
 for ep in range(epochs):
  start=time.time();net.train();ls=[]
  for j in t.randperm(350).split(8):
   z=net(x[j]);g=y[j];p=z.sigmoid()
   loss=F.binary_cross_entropy_with_logits(z,g)+1-((2*(p*g).sum((1,2))+1)/(p.sum((1,2))+g.sum((1,2))+1)).mean()
   opt.zero_grad();loss.backward();opt.step();ls.append(loss.item())
  net.eval()
  with t.no_grad():
   p=t.cat([net(b)>0 for b in x[350:425].split(8)]);g=y[350:425]
   score=((2*(p*g).sum((1,2)))/(p.sum((1,2))+g.sum((1,2)))).mean().item()
  log.append([ep+1,np.mean(ls),score,time.time()-start]);print(idx,log[-1],flush=True)
  if score>best:best=score;winner=copy.deepcopy(net);export(winner,folder+'/M%d.mat'%idx)
  np.savetxt(folder+'/history%d.csv'%idx,log,delimiter=',',header='Epoch,Loss,ValDice,Seconds',comments='')
 with t.no_grad():return t.cat([winner(b).sigmoid() for b in x[425:].split(8)]).numpy()
def run(folder='rerun',epochs=8):
 os.makedirs(folder,exist_ok=True)
 ids=[r['ID'] for r in csv.DictReader(open('split.csv'))]
 x=np.stack([c.imread('data/'+i+'.png')[:,:,::-1] for i in ids])
 g=np.stack([c.imread('data/'+i+'_segmentation.png',0)>0 for i in ids])
 p=train(x,g,2,folder,epochs);v=np.stack(list(map(prep,x)));q=train(v,g,3,folder,epochs)
 savemat(folder+'/check.mat',dict(X=x[425],V=v[425],P=p[0],Q=q[0]))
 with open(folder+'/scores.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('ID Method Dice IoU Precision Recall Area GT'.split())
  for j,id in enumerate(ids[425:]):
   m=[otsu(x[j+425]),p[j]>.5,q[j]>.5,post(q[j]>.5)]
   for k,r in enumerate(m):w.writerow([id,k+1,*metrics(r,g[j+425])])
   c.imwrite(folder+'/'+id+'.png',np.hstack(m).astype('uint8')*255)
if __name__=='__main__':run()
