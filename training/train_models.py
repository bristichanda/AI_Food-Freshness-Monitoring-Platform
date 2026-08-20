from pathlib import Path
import random,math,json,numpy as np,torch,xgboost as xgb
from PIL import Image,ImageDraw,ImageFilter
from torch import nn
from torch.utils.data import Dataset,DataLoader,random_split
from torchvision import transforms
random.seed(42);np.random.seed(42);torch.manual_seed(42)
ROOT=Path(__file__).resolve().parents[1]; M=ROOT/'backend/models'; M.mkdir(parents=True,exist_ok=True); S=64

def img(k,bad=False):
 b=tuple(np.random.randint(225,255,3).tolist()); im=Image.new('RGB',(S,S),b);d=ImageDraw.Draw(im);cx=cy=32
 if k==0:
  r=random.randint(17,21);c=(220,40,35);d.ellipse((cx-r,cy-r,cx+2,cy+r),fill=c);d.ellipse((cx-2,cy-r,cx+r,cy+r),fill=c);d.rectangle((30,10,34,18),fill=(80,50,20))
 elif k==1:
  r=random.randint(17,21);c=(245,135,20);d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=c)
 else:
  pts=[(cx-24+48*t,cy+int(13*math.sin(math.pi*t))) for t in np.linspace(0,1,25)];d.line(pts,fill=(245,210,45),width=9,joint='curve')
 if bad:
  for _ in range(random.randint(4,10)):
   x=random.randint(12,52);y=random.randint(12,52);r=random.randint(2,5);d.ellipse((x-r,y-r,x+r,y+r),fill=(70,40,20))
  if random.random()<.5:im=im.filter(ImageFilter.GaussianBlur(.7))
 return im
class DS(Dataset):
 def __init__(self,n=180,bad=False):self.a=[(k,i,bool(i%2)) for k in range(3) for i in range(n)];self.bad=bad;self.tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
 def __len__(self):return len(self.a)
 def __getitem__(self,i):k,j,b=self.a[i];return self.tf(img(k,b if self.bad else False)),(int(b) if self.bad else k)
class Net(nn.Module):
 def __init__(self,o):
  super().__init__();self.f=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(24,48,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1));self.c=nn.Sequential(nn.Flatten(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,o))
 def forward(self,x):return self.c(self.f(x))
def train(ds,path,o):
 tr,va=random_split(ds,[int(len(ds)*.8),len(ds)-int(len(ds)*.8)],generator=torch.Generator().manual_seed(42));dl=DataLoader(tr,32,shuffle=True);vl=DataLoader(va,32);m=Net(o);op=torch.optim.Adam(m.parameters(),1e-3);loss=nn.CrossEntropyLoss();best=0
 for _ in range(6):
  m.train()
  for x,y in dl:op.zero_grad();z=m(x);l=loss(z,y);l.backward();op.step()
  m.eval();c=t=0
  with torch.no_grad():
   for x,y in vl:z=m(x);c+=(z.argmax(1)==y).sum().item();t+=len(y)
  best=max(best,c/t)
 torch.save(m.state_dict(),path);return best
fa=train(DS(),M/'fruit_detector.pt',3);qa=train(DS(bad=True),M/'freshness_model.pt',2)
rows=[];ys=[]
for _ in range(3000):
 f=random.randrange(3);fr=random.uniform(.35,1);temp=random.uniform(2,32);hum=random.uniform(40,95);dur=random.uniform(0,12);st=random.randrange(3);ideal=[4,7,13][f];base=[10,14,7][f];life=max(.2,base*fr+[0,2,3][st]-.35*abs(temp-ideal)-.06*max(0,abs(hum-75)-10)-.35*dur+random.gauss(0,.7));rows.append([f,fr,temp,hum,dur,st]);ys.append(life)
r=xgb.XGBRegressor(n_estimators=80,max_depth=4,learning_rate=.07,objective='reg:squarederror',random_state=42);r.fit(np.array(rows),np.array(ys));r.save_model(str(M/'shelf_life_model.json'))
json.dump({'fruit_classes':['Apple','Orange','Banana'],'storage_types':['room','refrigerator','cold_storage'],'fruit_validation_accuracy':fa,'freshness_validation_accuracy':qa},open(M/'model_meta.json','w'),indent=2)
print('trained',fa,qa)
