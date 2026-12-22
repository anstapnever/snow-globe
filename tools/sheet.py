"""python tools/sheet.py frames sheet.jpg 4 0,24,48   contact sheet, the fastest way to judge a shot"""
import sys,os
from PIL import Image
d,out,cols=sys.argv[1],sys.argv[2],int(sys.argv[3]); fr=[int(x) for x in sys.argv[4].split(',')]; w=1920//cols
im=[Image.open(f'{d}/{f:05d}.png').convert('RGB').resize((w,w*9//16)) for f in fr if os.path.exists(f'{d}/{f:05d}.png')]
r=(len(im)+cols-1)//cols; S=Image.new('RGB',(cols*w,r*(w*9//16)))
for i,a in enumerate(im): S.paste(a,((i%cols)*w,(i//cols)*(w*9//16)))
S.save(out,quality=88)
