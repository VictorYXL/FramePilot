from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import numpy as np,json
root=Path('others/temp/p2p_shop')
s=json.loads((root/'scores.json').read_text())
I=Image.new('RGB',(1040,850),'#101925')
d=ImageDraw.Draw(I)
def txt(x,y,t,n=20,c='#ebf1fa'):
 d.text((x,y),t,font=ImageFont.truetype('others/temp/c6112429/expert/NotoSansSC-Regular.otf',n),fill=c)
txt(28,14,'OpenP2P   /   购买短炮    ·    离线按键对照',28)
txt(28,65,'上方为玩家录像，非模型操作画面。每格代表一次按键预测所在的帧。',18)
for j,x in enumerate([s['validation'],s['test']]):
 y=106+360*j
 rgb=np.load('others/temp/buy_one/%d.npz'%x['window'])['rgb']
 txt(28,y,['验证片段','测试片段'][j],23)
 for i,idx in enumerate([8,x['truth'][1][0],len(rgb)-1]):
  I.paste(Image.fromarray(rgb[idx]).resize((192,144)),(184+288*i,y+4))
 for i,(k,v) in enumerate([('truth','B'),('pred','B'),('truth','L'),('pred','L')]):
  z=y+168+i*39
  col='#64ddbd' if k=='truth' else '#ffb36b'
  txt(28,z,('玩家' if k=='truth' else '模型')+'  '+('B 键' if v=='B' else '左键'),18,col)
  d.rectangle((144,z+3,1008,z+25),fill='#22334b')
  for t,b in x[k]:
   if b==v:d.rectangle((144+t*10,z+3,152+t*10,z+25),fill=col)
 for i in range(5):txt(141+i*200,y+319,str(i*20)+' 帧',15,'#acbfd6')
I.save(root/'comparison.png')
