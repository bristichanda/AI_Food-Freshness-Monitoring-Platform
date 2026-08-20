from pathlib import Path
from datetime import datetime,timedelta
import hashlib,hmac,secrets,sqlite3,uuid
import cv2,numpy as np,torch,xgboost as xgb,jwt
from PIL import Image
from fastapi import FastAPI,File,Form,UploadFile,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from torchvision import transforms

BASE=Path(__file__).resolve().parent; MODELS=BASE/'models'; UPLOADS=BASE.parent/'data/uploads'; UPLOADS.mkdir(parents=True,exist_ok=True); DB=BASE/'foodfreshness.db'; SECRET='freshsense-local-secret-key-2026-strong'
FRUITS=['Apple','Orange','Banana'];STORAGE=['room','refrigerator','cold_storage'];LABELS={'room':'Room','refrigerator':'Refrigerator','cold_storage':'Cold Storage'}
class CNN(torch.nn.Module):
 def __init__(self,n):
  super().__init__();self.f=torch.nn.Sequential(torch.nn.Conv2d(3,12,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(12,24,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(24,48,3,padding=1),torch.nn.ReLU(),torch.nn.AdaptiveAvgPool2d(1));self.c=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(48,24),torch.nn.ReLU(),torch.nn.Linear(24,n))
 def forward(self,x):return self.c(self.f(x))
fruit_model=CNN(3);fruit_model.load_state_dict(torch.load(MODELS/'fruit_detector.pt',map_location='cpu'));fruit_model.eval();fresh_model=CNN(2);fresh_model.load_state_dict(torch.load(MODELS/'freshness_model.pt',map_location='cpu'));fresh_model.eval();shelf=xgb.XGBRegressor();shelf.load_model(str(MODELS/'shelf_life_model.json'))
tf=transforms.Compose([transforms.Resize((64,64)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
app=FastAPI(title='Food Freshness Monitoring Platform');app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:5173','http://127.0.0.1:5173'],allow_methods=['*'],allow_headers=['*'])
def con():
 c=sqlite3.connect(DB);c.row_factory=sqlite3.Row;return c
c=con();c.execute('CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT,email TEXT UNIQUE,password TEXT)');c.execute('CREATE TABLE IF NOT EXISTS analyses(id INTEGER PRIMARY KEY AUTOINCREMENT,user_id INTEGER,fruit TEXT,freshness TEXT,score REAL,risk REAL,shelf REAL,temp REAL,humidity REAL,storage TEXT,created_at TEXT)');c.commit();c.close()
def hp(p):
 s=secrets.token_hex(16);return s+'$'+hashlib.pbkdf2_hmac('sha256',p.encode(),s.encode(),100000).hex()
def vp(p,v):
 s,k=v.split('$',1);return hmac.compare_digest(hashlib.pbkdf2_hmac('sha256',p.encode(),s.encode(),100000).hex(),k)
def tok(i):return jwt.encode({'sub':i,'exp':datetime.utcnow()+timedelta(hours=12)},SECRET,algorithm='HS256')
class Auth(BaseModel):name:str='';email:str;password:str
@app.get('/api/health')
def health():return {'status':'ok','models':{'fruit_detector':True,'freshness_classifier':True,'shelf_life_regressor':True}}
@app.post('/api/auth/register')
def register(a:Auth):
 c=con()
 try:c.execute('INSERT INTO users(name,email,password) VALUES(?,?,?)',(a.name,a.email.lower(),hp(a.password)));c.commit();u=c.execute('SELECT id,name,email FROM users WHERE email=?',(a.email.lower(),)).fetchone()
 except sqlite3.IntegrityError:c.close();raise HTTPException(400,'Email is already registered')
 c.close();return {'token':tok(u['id']),'user':dict(u)}
@app.post('/api/auth/login')
def login(a:Auth):
 c=con();u=c.execute('SELECT * FROM users WHERE email=?',(a.email.lower(),)).fetchone();c.close()
 if not u or not vp(a.password,u['password']):raise HTTPException(401,'Invalid email or password')
 return {'token':tok(u['id']),'user':{'id':u['id'],'name':u['name'],'email':u['email']}}
def damage(path):
 im=cv2.imread(str(path));h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);mask=cv2.inRange(h,np.array([0,30,0]),np.array([40,255,80]));return float(np.mean(mask>0)*100)
def analyse(path,temp,hum,storage,duration):
 x=tf(Image.open(path).convert('RGB')).unsqueeze(0)
 with torch.no_grad():fp=torch.softmax(fruit_model(x),1)[0].numpy();qp=torch.softmax(fresh_model(x),1)[0].numpy()
 fi=int(fp.argmax());fruit=FRUITS[fi];fresh=float(qp[0]);rotten=float(qp[1]);d=damage(path);sc=STORAGE.index(storage);days=float(shelf.predict(np.array([[fi,fresh,temp,hum,duration,sc]],dtype=float))[0]);days=max(.2,min(30,days))
 ideal=[4,7,13][fi];visual=max(0,min(100,fresh*100-d*.45));store=max(0,min(100,100-abs(temp-ideal)*3-abs(hum-75)*.35));life=max(0,min(100,days/14*100));age=max(0,min(100,100-duration*7));score=round(.4*visual+.25*store+.2*life+.15*age,1);risk=round(min(100,max(0,rotten*70+d*.35+(100-score)*.35)),1)
 status='Fresh' if score>=85 else 'Good' if score>=70 else 'Acceptable' if score>=50 else 'Near Spoilage' if score>=30 else 'Spoiled'
 rec='Keep the item in the selected storage conditions and use it within the estimated shelf-life window.'
 if risk>=65:rec='Consume soon and keep the item separate from fresh produce.'
 elif temp>10 and fruit in ('Apple','Orange'):rec='Move the item to a cooler storage area to slow quality loss.'
 elif hum>90:rec='Reduce humidity and improve air circulation around the item.'
 return {'fruit':fruit,'fruit_confidence':round(float(fp[fi])*100,1),'freshness_status':status,'freshness_score':score,'freshness_confidence':round(fresh*100,1),'spoilage_risk':risk,'surface_damage':round(d,1),'shelf_life_days':round(days,1),'storage':LABELS[storage],'temperature':temp,'humidity':hum,'recommendation':rec}
@app.post('/api/analyze')
async def analyze(file:UploadFile=File(...),temperature:float=Form(4),humidity:float=Form(75),storage:str=Form('refrigerator'),storage_duration:float=Form(0),user_id:int=Form(0)):
 if user_id<1:raise HTTPException(401,'Please sign in before running an analysis')
 if not file.content_type or not file.content_type.startswith('image/'):raise HTTPException(400,'Please upload an image')
 data=await file.read()
 if len(data)>10*1024*1024:raise HTTPException(400,'Image must be smaller than 10MB')
 p=UPLOADS/(uuid.uuid4().hex+'_'+Path(file.filename or 'image.jpg').name);p.write_bytes(data)
 try:r=analyse(p,temperature,humidity,storage,storage_duration)
 except Exception as e:p.unlink(missing_ok=True);raise HTTPException(400,f'Could not analyse image: {e}')
 c=con();c.execute('INSERT INTO analyses(user_id,fruit,freshness,score,risk,shelf,temp,humidity,storage,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)',(user_id,r['fruit'],r['freshness_status'],r['freshness_score'],r['spoilage_risk'],r['shelf_life_days'],temperature,humidity,storage,datetime.utcnow().isoformat()));c.commit();c.close();return r
