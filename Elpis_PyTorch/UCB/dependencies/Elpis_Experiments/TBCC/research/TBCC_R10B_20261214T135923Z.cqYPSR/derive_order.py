from pathlib import Path
s=Path('tri_coords.c').read_text()
a='unsigned j=(unsigned)(t-pub->key.byte_origin);';assert s.count(a)==1
s=s.replace(a,a+'''\n  unsigned shift=0;
  if(COORD_MODE==2){unsigned order=(unsigned)pub->value[0];if(order>255){x->failed=1;return 0;}shift=(order>>(2*j))&3u;}''')
s=s.replace('(k+(COORD_MODE==2?j:0))%4','(k+shift)%4')
a='norm(h,x->w.nw,x->w.nb,q);';assert s.count(a)==1
s=s.replace(a,a+'''
 if(COORD_MODE==3&&x->s.f.base.pub[2].id){
  float a4[4],mx=q[0],sum=0,rot[4]={0};for(unsigned k=1;k<4;k++)if(q[k]>mx)mx=q[k];
  for(unsigned k=0;k<4;k++){a4[k]=expf(4.f*(q[k]-mx));sum+=a4[k];}
  for(unsigned k=0;k<4;k++)for(unsigned j=0;j<4;j++)rot[k]+=a4[j]/sum*coords[(k+j)%4];
  memcpy(coords,rot,sizeof coords);
 }
''')
Path('tri_order.c').write_text(s)
s=Path('task_verified_coords.c').read_text().replace('#include "tri_coords.c"','#include "tri_order.c"');Path('task_verified_order.c').write_text(s)
s=Path('task_coords.c').read_text().replace('#include "task_verified_coords.c"','#include "task_verified_order.c"')
s=s.replace('int task_multi(','''int task_order_valid(const uint8_t*p){if(!p)return 0;unsigned seen=0;for(unsigned i=32;i<36;i++){if(p[i]<65||p[i]>68)return 0;unsigned bit=1u<<(p[i]-65);if(seen&bit)return 0;seen|=bit;}return seen==15;}
int task_multi(''')
s=s.replace('if(!parse_prompt(prompt,snap)||','if(!task_order_valid(prompt)||!parse_prompt(prompt,snap)||').replace('i<32;i++)if(!observed_byte','i<36;i++)if(!observed_byte')
a=' result[2]=(int16_t)((code*8192+7)/15-4096);';assert s.count(a)==1
s=s.replace(a,a+'\n if(COORD_MODE==2)for(unsigned j=0;j<4;j++)result[0]|=(int16_t)((prompt[32+j]-65u)<<(2*j));')
Path('task_order.c').write_text(s)
