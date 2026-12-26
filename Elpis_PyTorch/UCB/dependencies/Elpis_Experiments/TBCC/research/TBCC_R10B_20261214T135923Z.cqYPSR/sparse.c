#include "route.c"
/* Observed-stream only. Audit all masks for first 32 observations, then every 8.
 * Between audits score state is frozen; no selected-only feedback bias. */
int sparse_replay(const float*flat,const float*z,const uint8_t*b,size_t n,float*logits,uint8_t*choices,unsigned*evaluations){
 if(!flat||!z||!b||!logits||!choices||!evaluations||!n||n>4096||!have_avx())return 0;
 for(size_t i=0;i<20192;i++)if(!isfinite(flat[i]))return 0;
 for(size_t i=0;i<n*79;i++)if(!isfinite(z[i]))return 0;
 weights w;memcpy(&w,flat,sizeof w);e0_padded e;e0_pack(&w.micro,&e);decoder d={0};double s[4]={0};unsigned count=0;
 for(size_t t=0;t<n;t++){
  float h[32],x[32],l[8];memcpy(h,w.emb[t?b[t-1]:256],128);block(&w,&d,0,h);block(&w,&d,1,h);norm(h,w.nw,w.nb,x);
  unsigned a=avail(z+t*79),c=choose(s,a,t);choices[t]=(uint8_t)c;
  if(t<32||t%8==0){double decay=.96875;
   for(unsigned m=0;m<4;m++){candidate(&w,&e,z+t*79,x,m,l);count++;for(unsigned j=0;j<8;j++)if(!isfinite(l[j]))return 0;if(m==c)memcpy(logits+8*t,l,32);s[m]=decay*s[m]+(1-decay)*loss(l,b[t]);}
  }else{candidate(&w,&e,z+t*79,x,c,l);count++;for(unsigned j=0;j<8;j++)if(!isfinite(l[j]))return 0;memcpy(logits+8*t,l,32);}
  for(unsigned p=0;p<2;p++)for(unsigned j=0;j<2;j++)memcpy(d.kv[p][j][t%16],d.stage[p][j],128);
  d.tick++;
 }
 *evaluations=count;return 1;
}
