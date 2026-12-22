#include "chx.h"
#include <string.h>
const uint8_t chx_table[128]={
#include "table.inc"
};
size_t chx_window_size(void){return sizeof(chx_window);}
size_t chx_bytes(uint32_t c,unsigned p){
 if(!c||c>CHX_MAX_CAPACITY||(c&(c-1))||p>1)return 0;
 return (size_t)c*(p?1:2);
}
int chx_compose(unsigned a,unsigned b,unsigned lut,uint8_t *out){
 if(!out||a>15||b>15||lut>1)return -1;
 *out=lut?chx_lut((uint8_t)a,(uint8_t)b):chx_direct((uint8_t)a,(uint8_t)b);return 0;
}
int chx_init(chx_window *w,uint8_t *buf,size_t len,uint32_t cap,unsigned p,unsigned lut){
 size_t n=chx_bytes(cap,p);
 if(!w||!buf||!n||len!=n||lut>1)return -1;
 memset(buf,p?0x99:9,n); *w=(chx_window){buf,0,cap,(uint8_t)p,(uint8_t)lut};return 0;
}
static inline uint8_t get(const chx_window *w,unsigned i){
 return w->packed?(uint8_t)((w->tree[i>>1]>>((i&1)?0:4))&15):w->tree[i];
}
static inline void put(chx_window *w,unsigned i,uint8_t v){
 if(!w->packed){w->tree[i]=v;return;}
 unsigned s=(i&1)?0:4; uint8_t mask=(uint8_t)(15u<<s);
 w->tree[i>>1]=(uint8_t)((w->tree[i>>1]&~mask)|(v<<s));
}
static inline uint8_t join(const chx_window *w,uint8_t a,uint8_t b){return w->lut?chx_lut(a,b):chx_direct(a,b);}
uint64_t chx_start(const chx_window *w){return w->end>w->cap?w->end-w->cap:0;}
int chx_append(chx_window *w,unsigned r){
 if(!w||r>15)return -1;
 if(w->end>=CHX_MAX_COUNTER)return -2;
 unsigned i=w->cap+(unsigned)(w->end%w->cap);put(w,i,(uint8_t)r);
 while(i>1){i>>=1;put(w,i,join(w,get(w,2*i),get(w,2*i+1)));}
 ++w->end;return 0;
}
static uint8_t range(const chx_window *w,unsigned lo,unsigned hi){
 unsigned l=lo+w->cap,r=hi+w->cap;uint8_t a=9,b=9;
 while(l<r){if(l&1)a=join(w,a,get(w,l++));if(r&1)b=join(w,get(w,--r),b);l>>=1;r>>=1;}
 return join(w,a,b);
}
int chx_query(const chx_window *w,uint64_t lo,uint64_t hi,uint8_t *out){
 if(!w||!out||lo>hi||lo<chx_start(w)||hi>w->end)return -1;
 unsigned len=(unsigned)(hi-lo),pos=(unsigned)(lo%w->cap),head=w->cap-pos;
 if(head>len)head=len;
 *out=join(w,range(w,pos,pos+head),range(w,0,len-head));return 0;
}
